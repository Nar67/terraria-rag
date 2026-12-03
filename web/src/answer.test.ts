import { describe, expect, it } from 'vitest'
import { parseSSE, type Source } from './api'
import { compareSources, linkCitations, linkItems, treeLink } from './answer'

const SOURCES = [
  { n: 1, title: 'King Slime', section: 'King Slime', url: 'https://w/King_Slime', kind: 'content', cited: false },
  { n: 2, title: 'Slime', section: 'Slime', url: 'https://w/Slime', kind: 'content', cited: false },
] satisfies Source[]

describe('answer links', () => {
  it('links citations to their pages; unknown numbers stay', () => {
    expect(linkCitations('Royal Gel [1][2], see [9].', SOURCES)).toBe(
      'Royal Gel [[1]](https://w/King_Slime)[[2]](https://w/Slime), see [9].')
  })

  it('links the item mentions the API found, then the citations', () => {
    const text = "Craft the Terra Blades [1] and True Night's Edge."
    const items = [{ item: 'Terra Blade', start: 10, end: 22 }, { item: "True Night's Edge", start: 31, end: 48 }]
    expect(linkCitations(linkItems(text, items), SOURCES)).toBe(
      'Craft the [Terra Blades](?tree=Terra%20Blade) [[1]](https://w/King_Slime) and ' +
      "[True Night's Edge](?tree=True%20Night's%20Edge).")
    expect(linkItems('no items', [])).toBe('no items')
  })

  it('reads the item back from a tree link', () => {
    expect(treeLink('?tree=Terra%20Blade')).toBe('Terra Blade')
    expect(treeLink('https://w/Slime')).toBeNull()
  })

  it('marks pages found by both searches', () => {
    const rows = compareSources(SOURCES, [SOURCES[1]])
    expect(rows[0].left).toEqual({ section: 'King Slime', shared: false })
    expect(rows[1].left).toEqual({ section: 'Slime', shared: true })
    expect(rows[0].right).toEqual({ section: 'Slime', shared: true })
    expect(rows[1].right).toBeNull()
  })
})

describe('parseSSE', () => {
  it('returns whole events and keeps a partial one for the next chunk', () => {
    const { events, rest } = parseSSE(
      'event: answer\ndata: {"text": "Hi"}\n\nevent: search\ndata: {"query": "q", "pages": []}\n\nevent: ans')
    expect(events).toEqual([
      { event: 'answer', data: { text: 'Hi' } },
      { event: 'search', data: { query: 'q', pages: [] } },
    ])
    expect(rest).toBe('event: ans')
  })
})
