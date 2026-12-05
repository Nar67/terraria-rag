// Client for the terraria-rag HTTP API (api.py). In development Vite proxies
// /v1 to the API (vite.config.ts); in production FastAPI serves this app.

export type Mode = 'hybrid' | 'vector' | 'bm25'

export interface Source {
  n: number
  title: string
  section: string
  url: string
  kind: 'content' | 'history' | 'facts'
  cited: boolean
}

export interface ItemMention {
  item: string
  start: number
  end: number
}

export interface Answer {
  question: string
  answer: string
  status: 'answered' | 'partial' | 'not_found'
  signals: { title_named: boolean; fact_sources: string[]; citation_coverage: number; cited: number[] }
  sources: Source[]
  closest_pages: { title: string; url: string }[]
  lookup: boolean
  searches: string[]
  model: string
  seconds: number
  budget_forced: boolean
  cut_off: boolean
  items: ItemMention[]
  crafting_trees: string[]
  followups: string[]
  request_id?: string | null
  license: string
}

export interface AskBody {
  question: string
  k: number
  mode: Mode
  agent: boolean
  think: boolean | null
}

export interface Health {
  status: 'ok' | 'degraded'
  // online (RAG_PUBLIC) only status, model_server.ok and index.chunks are sent
  index: { build?: string | null; embedding_model?: string | null; chunks: number }
  model_server: { url?: string; ok: boolean; models?: string[]; error?: string }
}

// Events of POST /v1/ask/stream, in the order they come.
export type StreamEvent =
  | { event: 'search'; data: { query: string; pages: string[] } }
  | { event: 'sources'; data: { lookup: boolean; sources: Source[] } }
  | { event: 'reasoning'; data: { text: string } }
  | { event: 'answer'; data: { text: string } }
  | { event: 'done'; data: Answer }
  | { event: 'followups'; data: { questions: string[] } }  // after 'done'
  | { event: 'error'; data: { status: number; detail: string } }

async function check(r: Response): Promise<Response> {
  if (r.ok) return r
  let detail = r.statusText
  try {
    const body = await r.json()
    detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
  } catch {
    // not JSON: keep the status text
  }
  throw new Error(`${r.status}: ${detail}`)
}

async function get<T>(path: string): Promise<T> {
  return (await check(await fetch(path))).json()
}

export const health = () => get<Health>('/v1/health')
export const craftableItems = () => get<string[]>('/v1/items')

export async function search(question: string, k: number, mode: Mode): Promise<Source[]> {
  const r = await check(await fetch('/v1/search', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ question, k, mode }),
  }))
  return (await r.json()).sources
}

/** Thumbs up/down on an answer (logged by its request id, no text). */
export async function sendFeedback(requestId: string, rating: 'up' | 'down'): Promise<void> {
  await check(await fetch('/v1/feedback', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ request_id: requestId, rating }),
  }))
}

/** Splits a Server-Sent Events buffer into complete events and the rest. */
export function parseSSE(buffer: string): { events: StreamEvent[]; rest: string } {
  const blocks = buffer.split('\n\n')
  const rest = blocks.pop() ?? ''
  const events: StreamEvent[] = []
  for (const block of blocks) {
    let event = ''
    const data: string[] = []
    for (const line of block.split('\n')) {
      if (line.startsWith('event: ')) event = line.slice(7)
      else if (line.startsWith('data: ')) data.push(line.slice(6))
    }
    if (event && data.length) events.push({ event, data: JSON.parse(data.join('\n')) } as StreamEvent)
  }
  return { events, rest }
}

/** POST /v1/ask/stream: calls onEvent for each event as it arrives. */
export async function askStream(body: AskBody, onEvent: (e: StreamEvent) => void, signal?: AbortSignal) {
  const r = await check(await fetch('/v1/ask/stream', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  }))
  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    const parsed = parseSSE(buffer + value)
    buffer = parsed.rest
    parsed.events.forEach(onEvent)
  }
}
