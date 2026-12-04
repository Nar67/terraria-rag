import { useEffect, useRef, useState } from 'react'
import { health, type Health } from './api'
import { AskView } from './AskView'
import { Icon } from './Icon'
import { DEFAULTS, useStored, type Settings } from './settings'
import { SettingsPanel } from './SettingsPanel'
import { TreeView } from './TreeView'

type Tab = 'ask' | 'tree'

// ?tree=<item> opens the crafting tree tab on that item (the item links in
// answers use it too, so a link can be opened in a new browser tab).
function fromUrl(): { tab: Tab; item: string | null } {
  const item = new URLSearchParams(location.search).get('tree')
  return { tab: item ? 'tree' : 'ask', item }
}

export default function App() {
  const [{ tab, item }, setView] = useState(fromUrl)
  const [settings, setSettings] = useStored<Settings>('settings', DEFAULTS)
  const [showSettings, setShowSettings] = useState(false)
  const [status, setStatus] = useState<Health | Error | null>(null)
  const settingsRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    health().then(setStatus, setStatus)
    const onPop = () => setView(fromUrl())
    addEventListener('popstate', onPop)
    return () => removeEventListener('popstate', onPop)
  }, [])

  // the settings popover closes on Escape or a click outside it
  useEffect(() => {
    if (!showSettings) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setShowSettings(false)
    const onClick = (e: MouseEvent) => {
      if (!settingsRef.current?.contains(e.target as Node)) setShowSettings(false)
    }
    addEventListener('keydown', onKey)
    addEventListener('mousedown', onClick)
    return () => { removeEventListener('keydown', onKey); removeEventListener('mousedown', onClick) }
  }, [showSettings])

  const go = (next: Tab, nextItem: string | null = null) => {
    history.pushState(null, '', next === 'tree' && nextItem ? `?tree=${encodeURIComponent(nextItem)}` : location.pathname)
    setView({ tab: next, item: nextItem })
  }
  const modelDown = status !== null && (status instanceof Error || !status.model_server.ok)

  return (
    <div className={tab === 'tree' ? 'app app-tree' : 'app'}>
      <header className="top">
        <a className="brand" href="/" onClick={e => { e.preventDefault(); go('ask') }}>
          <img src="/zenith.png" alt="" className="sprite" />
          <span>Terraria wiki assistant</span>
        </a>
        <nav className="seg" role="tablist" aria-label="View">
          <button role="tab" aria-selected={tab === 'ask'} onClick={() => go('ask')}>Ask</button>
          <button role="tab" aria-selected={tab === 'tree'} onClick={() => go('tree', item)}>Crafting tree</button>
        </nav>
        <div className="settings-anchor" ref={settingsRef}>
          <button className="icon-btn" aria-label="Settings" aria-expanded={showSettings}
                  onClick={() => setShowSettings(!showSettings)}>
            <Icon name="gear" />
            {modelDown && <span className="dot bad" title="model server down" />}
          </button>
          {showSettings && <SettingsPanel settings={settings} onChange={setSettings} status={status} />}
        </div>
      </header>

      <main>
        {/* both stay mounted, so switching tabs keeps the answer and the tree */}
        <div hidden={tab !== 'ask'}>
          <AskView settings={settings} onTree={name => go('tree', name)} />
        </div>
        <div hidden={tab !== 'tree'}>
          <TreeView item={item} onPick={name => go('tree', name)} />
        </div>
      </main>

      <footer hidden={tab === 'tree'}>
        Answers from the <a href="https://terraria.wiki.gg" target="_blank" rel="noreferrer">Terraria Wiki</a> with
        an open-weight model · wiki content CC BY-NC-SA 4.0 · game art © Re-Logic
      </footer>
    </div>
  )
}
