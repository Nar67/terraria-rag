import { useEffect, useState } from 'react'
import { craftableItems } from './api'
import { Icon } from './Icon'

const MAX_DEPTH = 8 // trees.MAX_DEPTH

/** The tree page the API draws (trees.as_html: pan/zoom, item details, raw
 * materials), in a frame; embed=1 leaves out its own title. */
export function TreeFrame({ item, amount = 1, depth = MAX_DEPTH }: { item: string; amount?: number; depth?: number }) {
  const src = `/v1/tree/${encodeURIComponent(item)}?format=html&embed=1&amount=${amount}&depth=${depth}`
  return <iframe className="tree-frame" title={`${item} crafting tree`} src={src} />
}

export function TreeView({ item, onPick }: { item: string | null; onPick: (item: string) => void }) {
  const [items, setItems] = useState<string[] | Error | null>(null)
  const [text, setText] = useState(item ?? 'Zenith')
  const [depth, setDepth] = useState(MAX_DEPTH)
  const [amount, setAmount] = useState(1)

  useEffect(() => { craftableItems().then(setItems, setItems) }, [])
  // an item picked elsewhere (an answer's link, the back button) fills the box
  const [lastItem, setLastItem] = useState(item)
  if (item !== lastItem) {
    setLastItem(item)
    if (item) setText(item)
  }

  const list = Array.isArray(items) ? items : []
  const known = list.find(i => i.toLowerCase() === text.trim().toLowerCase())
  const shown = known ?? item ?? 'Zenith'
  const wiki = `https://terraria.wiki.gg/wiki/${encodeURIComponent(shown.replace(/ /g, '_'))}`

  return (
    <div className="tree">
      <div className="tree-head">
        <h2>{shown}</h2>
        <a href={wiki} target="_blank" rel="noreferrer" className="link-btn">Wiki page <Icon name="external" size={14} /></a>
      </div>
      <div className="tree-controls">
        <label className="search-box grow">
          <Icon name="search" />
          <input list="craftable" value={text} aria-label="Item" placeholder="Search 2,800 craftable items"
                 onChange={e => {
                   setText(e.target.value)
                   const hit = list.find(i => i.toLowerCase() === e.target.value.trim().toLowerCase())
                   if (hit) onPick(hit)
                 }} />
          <datalist id="craftable">{list.map(i => <option key={i} value={i} />)}</datalist>
        </label>
        <label className="field inline">
          <span className="field-label">Levels <b>{depth}</b></span>
          <input type="range" min={1} max={MAX_DEPTH} value={depth} onChange={e => setDepth(Number(e.target.value))} />
        </label>
        <label className="field inline">
          <span className="field-label">How many</span>
          <input type="number" min={1} max={9999} value={amount}
                 onChange={e => setAmount(Math.min(9999, Math.max(1, Number(e.target.value) || 1)))} />
        </label>
      </div>
      {items instanceof Error && <div className="card error">Item list not available: {items.message}</div>}
      {Array.isArray(items) && items.length === 0 && <div className="card error">No recipe data in this index (facts.json).</div>}
      <TreeFrame item={shown} amount={amount} depth={depth} />
      <small className="note">Where an item has alternatives (Corruption / Crimson) the first recipe is shown; tap an item to switch
        or to mark it as one you already have.</small>
    </div>
  )
}
