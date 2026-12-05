import * as NodeCrypto from "node:crypto";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";

import {
  CommandId,
  MessageId,
  ModelSelection,
  ProjectId,
  ThreadId,
  TrimmedNonEmptyString,
} from "@t3tools/contracts";
import * as Effect from "effect/Effect";
import * as Layer from "effect/Layer";
import * as Schema from "effect/Schema";
import * as Semaphore from "effect/Semaphore";
import { HttpRouter, HttpServerRequest, HttpServerResponse } from "effect/http";

import * as ThreadManagementService from "./orchestration-v2/ThreadManagementService.ts";
import * as ProjectService from "./project/ProjectService.ts";

const NO_STORE = { "cache-control": "no-store" };
const DEFAULT_WORKSPACE_DIR = NodePath.join(
  process.env.T3CODE_HOME || NodePath.join(NodeOS.homedir(), ".t3-centrifuge"),
  "centrifuge-review-workspace",
);
const DEFAULT_PROJECT_TITLE = "Centrifuge Review";
const DEFAULT_PROVIDER = "codex";
const DEFAULT_MODEL = "gpt-5.6-luna";
const DEFAULT_MAX_TURNS = 12;
const DEFAULT_TIMEOUT_MS = 180_000;

interface WorkerSlotState {
  threadId: ThreadId | null;
  projectId: ProjectId | null;
  turnCount: number;
  batchNum: number;
  modelKey: string;
  systemHash: string;
  readonly semaphore: Semaphore.Semaphore;
}

interface PoolStats {
  totalTurns: number;
  totalInputTokens: number;
  totalCachedInputTokens: number;
  totalOutputTokens: number;
}

const decodeModelSelection = Schema.decodeUnknownEffect(ModelSelection);

function sha256(text: string): string {
  return NodeCrypto.createHash("sha256").update(text).digest("hex").slice(0, 16);
}

function isLocalhostRequest(request: HttpServerRequest.HttpServerRequest): boolean {
  // Reject cross-origin browser requests (CSRF guard); allow non-browser localhost tools (Python/curl).
  if (request.headers.origin !== undefined) {
    return false;
  }
  const host = (request.headers.host ?? "").toLowerCase();
  return (
    host === "" ||
    host.startsWith("127.0.0.1") ||
    host.startsWith("localhost") ||
    host.startsWith("[::1]")
  );
}

function jsonResponse(body: unknown, status = 200) {
  return HttpServerResponse.jsonUnsafe(body, { status, headers: NO_STORE });
}

interface TurnRequestBody {
  readonly workerSlot?: number;
  readonly maxTurnsPerWorker?: number;
  readonly provider?: string;
  readonly model?: string;
  readonly workspaceDir?: string;
  readonly projectTitle?: string;
  readonly systemPrompt?: string;
  readonly userPrompt?: string;
  readonly outputSchema?: Readonly<Record<string, Schema.Json>>;
  readonly timeoutMs?: number;
  readonly resetWorker?: boolean;
}

export const layer = Layer.unwrap(
  Effect.gen(function* () {
    const slots = new Map<number, WorkerSlotState>();
    const stats: PoolStats = {
      totalTurns: 0,
      totalInputTokens: 0,
      totalCachedInputTokens: 0,
      totalOutputTokens: 0,
    };
    const projectLock = Semaphore.makeUnsafe(1);
    const projectIdsByRoot = new Map<string, ProjectId>();

    const getSlot = (slotIndex: number): WorkerSlotState => {
      let state = slots.get(slotIndex);
      if (!state) {
        state = {
          threadId: null,
          projectId: null,
          turnCount: 0,
          batchNum: 0,
          modelKey: "",
          systemHash: "",
          semaphore: Semaphore.makeUnsafe(1),
        };
        slots.set(slotIndex, state);
      }
      return state;
    };

    const ensureProject = (workspaceDir: string, projectTitle: string) =>
      projectLock.withPermits(1)(
        Effect.gen(function* () {
          const normalized = NodePath.resolve(workspaceDir);
          const cached = projectIdsByRoot.get(normalized);
          const projects = yield* ProjectService.ProjectService;
          const snapshot = yield* projects.snapshot;
          if (cached && snapshot.projects.some((p) => p.id === cached)) {
            return cached;
          }
          const existing = snapshot.projects.find(
            (p) => NodePath.resolve(p.workspaceRoot) === normalized,
          );
          if (existing) {
            projectIdsByRoot.set(normalized, existing.id);
            return existing.id;
          }
          const projectId = ProjectId.make(
            `proj-centrifuge-${NodeCrypto.randomUUID().slice(0, 8)}`,
          );
          const created = yield* projects.create({
            commandId: CommandId.make(`cmd-proj-${NodeCrypto.randomUUID()}`),
            projectId,
            title: TrimmedNonEmptyString.make(projectTitle),
            workspaceRoot: TrimmedNonEmptyString.make(normalized),
            createWorkspaceRootIfMissing: true,
          });
          projectIdsByRoot.set(normalized, created.id);
          return created.id;
        }),
      );

    const statusRoute = HttpRouter.add(
      "GET",
      "/api/centrifuge-pool/status",
      Effect.gen(function* () {
        const request = yield* HttpServerRequest.HttpServerRequest;
        if (!isLocalhostRequest(request)) {
          return jsonResponse({ error: "localhost_only" }, 403);
        }
        const workers = [...slots.entries()]
          .sort(([a], [b]) => a - b)
          .map(([slot, s]) => ({
            workerSlot: slot,
            threadId: s.threadId,
            projectId: s.projectId,
            turnCount: s.turnCount,
            batchNum: s.batchNum,
            model: s.modelKey,
          }));
        const cacheHitRate =
          stats.totalInputTokens > 0
            ? Number((stats.totalCachedInputTokens / stats.totalInputTokens).toFixed(4))
            : 0;
        return jsonResponse({
          ok: true,
          workers,
          stats: { ...stats, cacheHitRate },
        });
      }),
    );

    const turnRoute = HttpRouter.add(
      "POST",
      "/api/centrifuge-pool/turn",
      Effect.gen(function* () {
        const request = yield* HttpServerRequest.HttpServerRequest;
        if (!isLocalhostRequest(request)) {
          return jsonResponse({ error: "localhost_only" }, 403);
        }
        const rawBody = yield* request.json.pipe(Effect.orElseSucceed(() => null));
        if (!rawBody || typeof rawBody !== "object") {
          return jsonResponse({ error: "invalid_json_body" }, 400);
        }
        const body = rawBody as TurnRequestBody;
        const userPrompt = typeof body.userPrompt === "string" ? body.userPrompt.trim() : "";
        if (!userPrompt) {
          return jsonResponse({ error: "missing_user_prompt" }, 400);
        }
        const systemPrompt = typeof body.systemPrompt === "string" ? body.systemPrompt.trim() : "";
        const workerSlot =
          typeof body.workerSlot === "number" && Number.isFinite(body.workerSlot)
            ? Math.max(0, Math.floor(body.workerSlot))
            : 0;
        const maxTurns =
          typeof body.maxTurnsPerWorker === "number" && body.maxTurnsPerWorker >= 1
            ? Math.floor(body.maxTurnsPerWorker)
            : DEFAULT_MAX_TURNS;
        const provider = (body.provider ?? DEFAULT_PROVIDER).trim() || DEFAULT_PROVIDER;
        const model = (body.model ?? DEFAULT_MODEL).trim() || DEFAULT_MODEL;
        const workspaceDir =
          (body.workspaceDir ?? DEFAULT_WORKSPACE_DIR).trim() || DEFAULT_WORKSPACE_DIR;
        const projectTitle =
          (body.projectTitle ?? DEFAULT_PROJECT_TITLE).trim() || DEFAULT_PROJECT_TITLE;
        const timeoutMs =
          typeof body.timeoutMs === "number" && body.timeoutMs >= 5_000
            ? Math.floor(body.timeoutMs)
            : DEFAULT_TIMEOUT_MS;
        const modelKey = `${provider}:${model}`;
        const sysHash = sha256(systemPrompt);

        const modelSelection = yield* decodeModelSelection({ provider, model }).pipe(
          Effect.mapError((err) => `invalid_model_selection: ${String(err)}`),
        );
        const projectId = yield* ensureProject(workspaceDir, projectTitle).pipe(
          Effect.mapError((err) => `project_init_failed: ${String(err)}`),
        );
        const threads = yield* ThreadManagementService.ThreadManagementService;
        const slot = getSlot(workerSlot);

        return yield* slot.semaphore.withPermits(1)(
          Effect.gen(function* () {
            const needsNewThread =
              Boolean(body.resetWorker) ||
              slot.threadId === null ||
              slot.projectId !== projectId ||
              slot.modelKey !== modelKey ||
              slot.systemHash !== sysHash ||
              slot.turnCount >= maxTurns;

            let isFirstTurn = false;
            if (needsNewThread) {
              slot.batchNum += 1;
              slot.turnCount = 0;
              slot.projectId = projectId;
              slot.modelKey = modelKey;
              slot.systemHash = sysHash;
              const newThreadId = ThreadId.make(
                `thr-centrifuge-w${workerSlot}-b${slot.batchNum}-${NodeCrypto.randomUUID().slice(0, 6)}`,
              );
              const title = `Centrifuge Worker #${workerSlot + 1} · Batch ${slot.batchNum}`;
              yield* threads.dispatch({
                type: "thread.create",
                createdBy: "agent",
                creationSource: "mcp",
                commandId: CommandId.make(`cmd-create-${NodeCrypto.randomUUID()}`),
                threadId: newThreadId,
                projectId,
                title,
                titleRenamed: true,
                modelSelection,
                runtimeMode: "approval-required",
                interactionMode: "default",
                branch: null,
                worktreePath: null,
              });
              slot.threadId = newThreadId;
              isFirstTurn = true;
            }

            const threadId = slot.threadId!;
            const turnText =
              isFirstTurn && systemPrompt ? `${systemPrompt}\n\n${userPrompt}` : userPrompt;

            const sent = yield* threads.sendToThread({
              projectId,
              commandId: CommandId.make(`cmd-send-${NodeCrypto.randomUUID()}`),
              threadId,
              messageId: MessageId.make(`msg-${NodeCrypto.randomUUID()}`),
              text: turnText,
              attachments: [],
              modelSelection,
              mode: "queue",
              ...(body.outputSchema ? { outputSchema: body.outputSchema } : {}),
              createdBy: "agent",
              creationSource: "mcp",
            });

            const waited = yield* threads.waitForThread({
              projectId,
              threadId,
              runId: sent.run.id,
              timeoutMs,
            });
            if (waited.timedOut) {
              return jsonResponse(
                { error: "turn_timeout", threadId, runId: sent.run.id, workerSlot },
                504,
              );
            }

            const projection = yield* threads.getThreadProjection(threadId);
            const run = projection.runs.find((r) => r.id === sent.run.id) ?? waited.run;
            const runStatus = run?.status ?? "unknown";
            if (runStatus !== "completed") {
              // Rotate thread on failure so next turn starts clean.
              slot.threadId = null;
              return jsonResponse(
                {
                  error: `run_${runStatus}`,
                  threadId,
                  runId: sent.run.id,
                  workerSlot,
                },
                502,
              );
            }

            // Prefer structured run.output if present; otherwise take the latest assistant message for this run.
            let text = "";
            if (
              run?.output &&
              typeof (run.output as { readonly json?: unknown }).json === "string"
            ) {
              text = (run.output as { readonly json: string }).json;
            } else {
              const runMessages = projection.messages.filter(
                (m) => m.role === "assistant" && m.runId === sent.run.id,
              );
              const lastMsg =
                runMessages.at(-1) ??
                projection.messages.filter((m) => m.role === "assistant").at(-1);
              text = lastMsg?.text ?? "";
            }

            // Extract token usage (including cachedInputTokens!) from providerTurns belonging to this run.
            const runAttempts = new Set(
              projection.attempts
                .filter((a) => a.runId === sent.run.id)
                .map((a) => a.providerTurnId),
            );
            const matchingTurns = projection.providerTurns.filter(
              (pt) => runAttempts.has(pt.id) && pt.tokenUsage !== undefined,
            );
            const latestTurnUsage =
              matchingTurns.at(-1)?.tokenUsage ??
              projection.providerTurns.filter((pt) => pt.tokenUsage !== undefined).at(-1)
                ?.tokenUsage;

            const inputTokens = latestTurnUsage?.inputTokens ?? 0;
            const cachedInputTokens = latestTurnUsage?.cachedInputTokens ?? 0;
            const outputTokens = latestTurnUsage?.outputTokens ?? 0;

            slot.turnCount += 1;
            stats.totalTurns += 1;
            stats.totalInputTokens += inputTokens;
            stats.totalCachedInputTokens += cachedInputTokens;
            stats.totalOutputTokens += outputTokens;

            return jsonResponse({
              text,
              threadId,
              projectId,
              runId: sent.run.id,
              workerSlot,
              turnIndex: slot.turnCount,
              isFirstTurn,
              provider,
              model,
              usage: {
                inputTokens,
                cachedInputTokens,
                outputTokens,
              },
            });
          }),
        );
      }).pipe(Effect.catch((err) => Effect.succeed(jsonResponse({ error: String(err) }, 500)))),
    );

    return Layer.mergeAll(statusRoute, turnRoute);
  }),
);
