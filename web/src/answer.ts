// Turning an answer's text into Markdown with links (ported from the
// Streamlit dashboard, DEVLOG §60/§85).
import type { ItemMention, Source } from './api'

/** The first mention of each item with a crafting tree (the API's offsets)
 * -> '[Iron Bars](?tree=Iron%20Bar)': a link to the crafting tree tab. */
export function linkItems(answer: string, items: ItemMention[] = []): string {
  // from the end, so the earlier offsets stay right
  for (const m of [...items].sort((a, b) => b.start - a.start)) {
    const text = answer.slice(m.start, m.end)
    answer = answer.slice(0, m.start) + `[${text}](?tree=${encodeURIComponent(m.item)})` + answer.slice(m.end)
  }
  return answer
}

/** '[3]' -> '[[3]](url)': each citation links to the page it cites; numbers
 * without a source stay as they are. A citation already inside a link is
 * left alone. */
export function linkCitations(answer: string, sources: Pick<Source, 'n' | 'url'>[]): string {
  const urls = new Map(sources.map(s => [s.n, s.url]))
  return answer.replace(/\[(\d+)\](?!\()/g, (whole, n) => {
    const url = urls.get(Number(n))
    return url ? `[[${n}]](${url})` : whole
  })
}

/** The item a link made by linkItems points to, or null for other links. */
export function treeLink(href: string | undefined): string | null {
  if (!href?.startsWith('?tree=')) return null
  return decodeURIComponent(href.slice('?tree='.length))
}

export const STATUS = {
  answered: { label: 'Answered', tone: 'good' },
  partial: { label: 'Partly answered', tone: 'warn' },
  not_found: { label: 'Not found in the wiki', tone: 'bad' },
} as const

/** Two ranked source lists side by side; `shared` marks pages in both. */
export function compareSources(a: Source[], b: Source[]) {
  const titlesA = new Set(a.map(s => s.title))
  const titlesB = new Set(b.map(s => s.title))
  return Array.from({ length: Math.max(a.length, b.length) }, (_, i) => ({
    rank: i + 1,
    left: a[i] ? { section: a[i].section, shared: titlesB.has(a[i].title) } : null,
    right: b[i] ? { section: b[i].section, shared: titlesA.has(b[i].title) } : null,
  }))
}
