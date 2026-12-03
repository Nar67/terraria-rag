import type { Health } from './api'
import { DEFAULTS, type Settings } from './settings'

function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T
  options: [T, string][]
  onChange: (v: T) => void
  label: string
}) {
  return (
    <div className="field">
      <span className="field-label">{label}</span>
      <div className="seg small" role="radiogroup" aria-label={label}>
        {options.map(([v, text]) => (
          <button key={v} role="radio" aria-checked={value === v} onClick={() => onChange(v)}>{text}</button>
        ))}
      </div>
    </div>
  )
}

function Switch({ checked, onChange, label, hint }: {
  checked: boolean
  onChange: (v: boolean) => void
  label: string
  hint: string
}) {
  return (
    <label className="switch-row">
      <span>
        {label}
        <small>{hint}</small>
      </span>
      <input type="checkbox" role="switch" checked={checked} onChange={e => onChange(e.target.checked)} />
    </label>
  )
}

export function SettingsPanel({ settings, onChange, status }: {
  settings: Settings
  onChange: (s: Settings) => void
  status: Health | Error | null
}) {
  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => onChange({ ...settings, [key]: value })
  const changed = JSON.stringify(settings) !== JSON.stringify(DEFAULTS)
  return (
    <section className="popover" aria-label="Settings">
      <Switch label="Agent mode" checked={settings.agent} onChange={v => set('agent', v)}
              hint="The model searches the wiki again for what's missing. Slower, better on multi-step questions." />
      <Segmented label="Reasoning" value={settings.reasoning} onChange={v => set('reasoning', v)}
                 options={[['default', 'Auto'], ['on', 'On'], ['off', 'Off']]} />
      <Segmented label="Search" value={settings.mode} onChange={v => set('mode', v)}
                 options={[['hybrid', 'Hybrid'], ['vector', 'Dense'], ['bm25', 'Keyword']]} />
      <label className="field">
        <span className="field-label">Wiki excerpts given to the model <b>{settings.k}</b></span>
        <input type="range" min={2} max={16} value={settings.k} onChange={e => set('k', Number(e.target.value))} />
      </label>
      <Switch label="Compare retrieval" checked={settings.compare} onChange={v => set('compare', v)}
              hint="Show hybrid vs dense-only sources side by side (no extra answer)." />

      <div className="popover-foot">
        <span className="health">
          {status === null ? 'Checking…'
            : status instanceof Error ? <><span className="dot bad" /> API not reachable</>
              : <>
                <span className={`dot ${status.model_server.ok ? 'good' : 'bad'}`} />
                {status.model_server.ok ? 'Model server up' : 'Model server down'}
                <small> · {status.index.chunks.toLocaleString()} excerpts</small>
              </>}
        </span>
        {changed && <button className="link-btn" onClick={() => onChange(DEFAULTS)}>Reset</button>}
      </div>
    </section>
  )
}
