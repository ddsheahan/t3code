import * as NodeCrypto from "node:crypto";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";

import {
  CommandId,
  MessageId,
  ModelSelection,
  type OrchestrationV2ProviderTurn,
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
const DEFAULT_PROVIDER = "pi";
const DEFAULT_MODEL = "openai-codex/gpt-6-luna";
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
  turnsWithoutUsage: number;
  totalFailures: number;
}

interface RunUsage {
  readonly inputTokens: number;
  readonly cachedInputTokens: number;
  readonly outputTokens: number;
  readonly source: "turnTokenUsage" | "tokenUsage" | "none";
}

/** Usage for one run only: per-turn ledgers when the provider reports them, else context snapshots. */
function runUsage(
  projection: {
    readonly attempts: ReadonlyArray<{
      readonly id: string;
      readonly runId: string;
      readonly providerTurnId: string | null;
    }>;
    readonly providerTurns: ReadonlyArray<OrchestrationV2ProviderTurn>;
  },
  runId: string,
): RunUsage {
  const attempts = projection.attempts.filter((a) => a.runId === runId);
  const attemptIds = new Set(attempts.map((a) => a.id));
  const turnIds = new Set(attempts.flatMap((a) => (a.providerTurnId ? [a.providerTurnId] : [])));
  const turns = projection.providerTurns.filter(
    (pt) => turnIds.has(pt.id) || (pt.runAttemptId !== null && attemptIds.has(pt.runAttemptId)),
  );
  const ledgers = turns.flatMap((pt) => (pt.turnTokenUsage ? [pt.turnTokenUsage] : []));
  if (ledgers.length > 0) {
    return {
      inputTokens: ledgers.reduce((sum, u) => sum + (u.inputTokens ?? 0), 0),
      cachedInputTokens: ledgers.reduce((sum, u) => sum + (u.cachedInputTokens ?? 0), 0),
      outputTokens: ledgers.reduce((sum, u) => sum + (u.outputTokens ?? 0), 0),
      source: "turnTokenUsage",
    };
  }
  const snapshots = turns.flatMap((pt) => (pt.tokenUsage ? [pt.tokenUsage] : []));
  if (snapshots.length > 0) {
    return {
      inputTokens: snapshots.reduce((sum, u) => sum + (u.inputTokens ?? 0), 0),
      cachedInputTokens: snapshots.reduce((sum, u) => sum + (u.cachedInputTokens ?? 0), 0),
      outputTokens: snapshots.reduce((sum, u) => sum + (u.outputTokens ?? 0), 0),
      source: "tokenUsage",
    };
  }
  return { inputTokens: 0, cachedInputTokens: 0, outputTokens: 0, source: "none" };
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
      turnsWithoutUsage: 0,
      totalFailures: 0,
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

        const deadline = Date.now() + timeoutMs;

        const runTurn = Effect.gen(function* () {
          // Callers time out after ~timeoutMs; a turn that starts after that only burns tokens.
          const remainingMs = deadline - Date.now();
          if (remainingMs < 5_000) {
            stats.totalFailures += 1;
            return jsonResponse({ error: "pool_busy", workerSlot }, 503);
          }
          const needsNewThread =
            Boolean(body.resetWorker) ||
            slot.threadId === null ||
            slot.projectId !== projectId ||
            slot.modelKey !== modelKey ||
            slot.systemHash !== sysHash ||
            slot.turnCount >= maxTurns;

          let isFirstTurn = false;
          if (needsNewThread) {
            const batchNum = slot.batchNum + 1;
            const newThreadId = ThreadId.make(
              `thr-centrifuge-w${workerSlot}-b${batchNum}-${NodeCrypto.randomUUID().slice(0, 6)}`,
            );
            const title = `Centrifuge Worker #${workerSlot + 1} · Batch ${batchNum}`;
            slot.threadId = null;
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
            slot.batchNum = batchNum;
            slot.turnCount = 0;
            slot.projectId = projectId;
            slot.modelKey = modelKey;
            slot.systemHash = sysHash;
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
            timeoutMs: Math.max(5_000, deadline - Date.now()),
          });
          if (waited.timedOut) {
            // A still-running turn would block the next queued prompt on this thread; stop it and rotate.
            slot.threadId = null;
            stats.totalFailures += 1;
            yield* threads
              .interruptThread({
                projectId,
                commandId: CommandId.make(`cmd-interrupt-${NodeCrypto.randomUUID()}`),
                threadId,
                runId: sent.run.id,
                reason: "centrifuge pool turn timeout",
              })
              .pipe(Effect.ignore);
            return jsonResponse(
              { error: "turn_timeout", threadId, runId: sent.run.id, workerSlot },
              504,
            );
          }

          const projection = yield* threads.getThreadProjection(threadId);
          const run = projection.runs.find((r) => r.id === sent.run.id) ?? waited.run;
          const runStatus = run?.status ?? "unknown";
          if (runStatus !== "completed") {
            slot.threadId = null;
            stats.totalFailures += 1;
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

          // Prefer structured run.output; otherwise this run's last assistant message. Never another run's
          // text: that would return the previous machine's verdict as this one's.
          let text = "";
          if (run?.output && typeof (run.output as { readonly json?: unknown }).json === "string") {
            text = (run.output as { readonly json: string }).json;
          } else {
            text =
              projection.messages
                .filter((m) => m.role === "assistant" && m.runId === sent.run.id)
                .at(-1)?.text ?? "";
          }

          slot.turnCount += 1;
          const { inputTokens, cachedInputTokens, outputTokens, source } = runUsage(
            projection,
            sent.run.id,
          );
          stats.totalTurns += 1;
          stats.totalInputTokens += inputTokens;
          stats.totalCachedInputTokens += cachedInputTokens;
          stats.totalOutputTokens += outputTokens;
          if (source === "none") stats.turnsWithoutUsage += 1;

          if (!text.trim()) {
            stats.totalFailures += 1;
            return jsonResponse(
              { error: "empty_response", threadId, runId: sent.run.id, workerSlot },
              502,
            );
          }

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
              source,
            },
          });
        });

        return yield* slot.semaphore.withPermits(1)(
          runTurn.pipe(
            // Any failure mid-turn leaves the thread in an unknown state; start the next turn fresh.
            Effect.tapError(() =>
              Effect.sync(() => {
                slot.threadId = null;
                stats.totalFailures += 1;
              }),
            ),
          ),
        );
      }).pipe(Effect.catch((err) => Effect.succeed(jsonResponse({ error: String(err) }, 500)))),
    );

    return Layer.mergeAll(statusRoute, turnRoute);
  }),
);
