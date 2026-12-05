import { useRef, useState, type FormEvent } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { askStream, search, sendFeedback, type Answer, type Source } from './api'
import { compareSources, linkCitations, linkItems, STATUS, treeLink } from './answer'
import { Icon } from './Icon'
import { useRecent, type Settings } from './settings'
import { TreeFrame } from './TreeView'

// Sprites: Terraria Wiki, CC BY-NC-SA 4.0 (web/public/examples/).
const EXAMPLES = [
  { q: 'How do I summon the Eye of Cthulhu?', icon: '/examples/suspicious-looking-eye.png', tag: 'Bosses' },
  { q: 'What do I need to craft the Zenith?', icon: '/zenith.png', tag: 'Crafting' },
  { q: 'What should I do after beating Skeletron?', icon: '/examples/muramasa.png', tag: 'Progression' },
  { q: 'When does the Truffle move in?', icon: '/examples/glowing-mushroom.png', tag: 'NPCs' },
]

interface Progress {
  status: string
  searches: { query: string; pages: string[] }[]
  reasoning: string
  text: string
}

const START: Progress = { status: 'Searching the wiki…', searches: [], reasoning: '', text: '' }

/** Markdown with citation links that open the wiki and item links that open the tree tab. */
function AnswerText({ markdown, onTree }: { markdown: string; onTree: (item: string) => void }) {
  return (
    <div className="prose">
      <Markdown remarkPlugins={[remarkGfm]} components={{
        a: ({ href, children }) => {
          const item = treeLink(href)
          if (item) {
            return <a href={href} className="item-link" title={`Crafting tree: ${item}`}
                      onClick={e => { if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); onTree(item) } }}>{children}</a>
          }
          const cite = typeof children === 'string' && /^\[\d+\]$/.test(children)
          return <a href={href} target="_blank" rel="noreferrer" className={cite ? 'cite' : undefined}>
            {cite ? children.slice(1, -1) : children}</a>
        },
      }}>{markdown}</Markdown>
    </div>
  )
}

export function AskView({ settings, onTree }: { settings: Settings; onTree: (item: string) => void }) {
  const [question, setQuestion] = useState('')
  const [asked, setAsked] = useState<string | null>(null)
  const [progress, setProgress] = useState<Progress | null>(null)
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [compared, setCompared] = useState<{ hybrid: Source[]; dense: Source[] } | Error | null>(null)
  // the agent's searches (with the pages they found) and the reasoning of the last answer
  const [found, setFound] = useState<Pick<Progress, 'searches' | 'reasoning'>>(START)
  // suggested next questions: null while they're on their way
  const [followups, setFollowups] = useState<string[] | null>(null)
  const [recent, addRecent] = useRecent()
  const abort = useRef<AbortController | null>(null)
  const run = useRef(0)  // events of an older question's stream are ignored
  const busy = progress !== null
  const idle = !busy && !answer && !error

  async function ask(q: string) {
    q = q.trim()
    if (q.length < 3 || busy) return
    abort.current?.abort()  // a stream still sending follow-ups
    const me = ++run.current
    const current = () => run.current === me
    setQuestion('')
    setAsked(q)
    addRecent(q)
    setAnswer(null)
    setError(null)
    setCompared(null)
    setFollowups(null)
    let p = START
    const update = (next: Partial<Progress>) => setProgress(p = { ...p, ...next })
    update({})
    abort.current = new AbortController()
    const opts = { ...settings }
    try {
      await askStream({
        question: q, k: opts.k, mode: opts.mode, agent: opts.agent,
        think: { default: null, on: true, off: false }[opts.reasoning],
      }, ({ event, data }) => {
        if (!current()) return
        if (event === 'search') update({ searches: [...p.searches, data], status: `Searching: ${data.query}` })
        else if (event === 'sources') update({ status: `Reading ${data.sources.length} wiki excerpts…` })
        else if (event === 'reasoning') update({ reasoning: p.reasoning + data.text, status: 'Thinking…' })
        else if (event === 'answer') update({ text: p.text + data.text, status: 'Writing…' })
        else if (event === 'done') {
          // show the answer now: the follow-ups come a moment later
          setAnswer(data)
          setFound({ searches: p.searches, reasoning: p.reasoning })
          setProgress(null)
        }
        else if (event === 'followups') setFollowups(data.questions)
        else if (event === 'error') setError(`${data.status}: ${data.detail}`)
      }, abort.current.signal)
    } catch (e) {
      if (!current()) return
      setError((e as Error).name === 'AbortError' ? 'Stopped.' : (e as Error).message)
    }
    if (!current()) return
    setFollowups(f => f ?? [])
    setProgress(null)
    if (opts.compare) {
      Promise.all([search(q, opts.k, 'hybrid'), search(q, opts.k, 'vector')])
        .then(([hybrid, dense]) => setCompared({ hybrid, dense }), e => setCompared(e))
    }
    setFound({ searches: p.searches, reasoning: p.reasoning })
  }

  const submit = (e: FormEvent) => {
    e.preventDefault()
    ask(question)
  }

  const form = (
    <form onSubmit={submit} className={`ask-form ${idle ? 'big' : ''}`}>
      <Icon name="search" />
      <input value={question} onChange={e => setQuestion(e.target.value)} maxLength={500} autoFocus
             placeholder={idle ? 'Ask about Terraria' : 'Ask another question'} aria-label="Question" />
      {/* separate keys: React must not turn the clicked Stop button into a
          submit button mid-click (the browser would then send the question again) */}
      {busy
        ? <button key="stop" type="button" className="round stop" aria-label="Stop"
                  onClick={e => { e.preventDefault(); abort.current?.abort() }}><Icon name="stop" /></button>
        : <button key="ask" type="submit" className="round" aria-label="Ask"
                  disabled={question.trim().length < 3}><Icon name="send" /></button>}
    </form>
  )

  if (idle) {
    return (
      <div className="home">
        <h2 className="hero-title">What do you want to know?</h2>
        <p className="hero-sub">Answers come from the Terraria Wiki, and every claim links to the page it came from.</p>
        {form}
        <div className="examples">
          {EXAMPLES.map(ex => (
            <button key={ex.q} className="example" onClick={() => ask(ex.q)}>
              <span className="example-icon"><img src={ex.icon} alt="" onError={e => e.currentTarget.remove()} /></span>
              <span><small>{ex.tag}</small>{ex.q}</span>
            </button>
          ))}
        </div>
        {recent.length > 0 && (
          <div className="recent">
            <span className="recent-label"><Icon name="clock" size={14} /> Recent</span>
            {recent.map(q => <button key={q} className="chip" onClick={() => ask(q)}>{q}</button>)}
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="ask">
      {form}
      <h2 className="question">{asked}</h2>

      {busy && (
        <article className="card answer streaming" aria-live="polite">
          <p className="status"><span className="spinner" /> {progress.status}
            {progress.reasoning && !progress.text && <small> {progress.reasoning.split(/\s+/).length} words</small>}</p>
          {progress.text && <AnswerText markdown={progress.text + ' ▌'} onTree={onTree} />}
        </article>
      )}

      {error && <div className="card error">{error}</div>}

      {answer && <AnswerCard answer={answer} agent={settings.agent} onTree={onTree}
                             searches={found.searches} reasoning={found.reasoning}
                             followups={followups} onAsk={ask} />}

      {compared && (
        <section className="card">
          <h3>Retrieval: hybrid vs dense-only</h3>
          {compared instanceof Error ? <p className="bad">{compared.message}</p> : (
            <table className="compare">
              <thead><tr><th>#</th><th>Hybrid</th><th>Dense only</th></tr></thead>
              <tbody>{compareSources(compared.hybrid, compared.dense).map(r => (
                <tr key={r.rank}>
                  <td>{r.rank}</td>
                  <td className={r.left?.shared ? 'shared' : ''}>{r.left?.section}</td>
                  <td className={r.right?.shared ? 'shared' : ''}>{r.right?.section}</td>
                </tr>
              ))}</tbody>
            </table>
          )}
          <small>Highlighted: the page is in both lists.</small>
        </section>
      )}
    </div>
  )
}

/** Was this answer helpful? One click, logged against the answer's request id. */
function Feedback({ requestId }: { requestId: string }) {
  const [sent, setSent] = useState<'up' | 'down' | 'failed' | null>(null)
  const rate = (rating: 'up' | 'down') =>
    sendFeedback(requestId, rating).then(() => setSent(rating), () => setSent('failed'))
  if (sent === 'failed') return <p className="feedback meta">Couldn't send the feedback.</p>
  if (sent) return <p className="feedback meta">Thanks for the feedback.</p>
  return (
    <div className="feedback">
      <span className="meta">Was this helpful?</span>
      <button type="button" className="pill" onClick={() => rate('up')} aria-label="Helpful"><Icon name="up" size={16} /></button>
      <button type="button" className="pill" onClick={() => rate('down')} aria-label="Not helpful"><Icon name="down" size={16} /></button>
    </div>
  )
}

/** Suggested next questions under an answer; a click asks one. */
function FollowUps({ questions, onAsk }: { questions: string[] | null; onAsk: (q: string) => void }) {
  if (questions === null) {
    return <div className="followups loading" aria-hidden="true"><span className="meta">Suggesting follow-ups…</span></div>
  }
  if (questions.length === 0) return null
  return (
    <nav className="followups" aria-label="Follow-up questions">
      <span className="meta">Ask next</span>
      {questions.map(q => (
        <button key={q} type="button" className="chip followup" onClick={() => onAsk(q)}>
          <Icon name="send" size={13} /> {q}
        </button>
      ))}
    </nav>
  )
}

function AnswerCard({ answer, agent, onTree, searches, reasoning, followups, onAsk }: {
  answer: Answer
  agent: boolean
  onTree: (item: string) => void
  searches: { query: string; pages: string[] }[]
  reasoning: string
  followups: string[] | null
  onAsk: (q: string) => void
}) {
  const status = STATUS[answer.status]
  const sig = answer.signals
  const cited = answer.sources.filter(s => s.cited).length
  return (
    <>
      <article className={`card answer tone-${status.tone}`}>
        <div className="answer-head">
          <span className={`badge ${status.tone}`}>{status.label}</span>
          <span className="meta">
            {answer.seconds} s · {agent ? `${answer.searches.length} extra search${answer.searches.length === 1 ? '' : 'es'}` : 'one search'}
            {' · '}{cited} of {answer.sources.length} sources cited{answer.lookup && ' · fast lookup'}
            {answer.budget_forced && ' · reasoning cut short'}
          </span>
        </div>
        <AnswerText markdown={linkCitations(linkItems(answer.answer, answer.items), answer.sources)} onTree={onTree} />
        {answer.status === 'not_found' && answer.closest_pages.length > 0 && (
          <div className="closest">
            <b>Closest pages, to check by hand:</b>
            <ul>{answer.closest_pages.map(p => <li key={p.url}><a href={p.url} target="_blank" rel="noreferrer">{p.title}</a></li>)}</ul>
          </div>
        )}
        {answer.crafting_trees.length > 0 && (
          <div className="answer-actions">
            {answer.crafting_trees.slice(0, 2).map(item => (
              <button key={item} className="pill" onClick={() => onTree(item)}><Icon name="tree" size={16} /> Crafting tree: {item}</button>
            ))}
          </div>
        )}
        {answer.status !== 'not_found' && <FollowUps questions={followups ?? (answer.followups.length ? answer.followups : null)} onAsk={onAsk} />}
        {answer.request_id && <Feedback key={answer.request_id} requestId={answer.request_id} />}
      </article>

      <section className="sources-strip" aria-label="Sources">
        {answer.sources.filter(s => s.cited).map(s => <SourceCard key={s.n} s={s} />)}
      </section>

      <div className="details-group">
        {answer.crafting_trees.slice(0, 1).map(item => (
          <details key={item}>
            <summary>Crafting tree preview: {item}</summary>
            <TreeFrame item={item} />
          </details>
        ))}
        <details>
          <summary>All sources <small>{answer.sources.length}</small></summary>
          <div className="sources-grid">{answer.sources.map(s => <SourceCard key={s.n} s={s} />)}</div>
        </details>
        {(searches.length > 0 || reasoning) && (
          <details>
            <summary>How the answer was found</summary>
            {searches.length > 0 && <>
              <h4>Extra searches</h4>
              <ul className="searches">{searches.map((s, i) => <li key={i}><q>{s.query}</q> → {s.pages.join(', ') || 'nothing new'}</li>)}</ul>
            </>}
            {reasoning && <>
              <h4>Reasoning</h4>
              <pre className="reasoning">{reasoning.trim()}</pre>
            </>}
          </details>
        )}
        <details>
          <summary>Support signals</summary>
          <dl className="signals">
            <div><dt>Page named in the question</dt><dd>{sig.title_named ? 'Yes' : 'No'}</dd></div>
            <div><dt>Fact sources</dt><dd>{sig.fact_sources.join(', ') || 'None'}</dd></div>
            <div><dt>Sentences cited</dt><dd>{Math.round(sig.citation_coverage * 100)}%</dd></div>
            <div><dt>Model</dt><dd className="mono">{answer.model}</dd></div>
          </dl>
          <small>Signals, not a confidence score: on the eval set none of them predicts a correct answer well
            (DEVLOG §57). A page named in the question is the best one.</small>
        </details>
      </div>
    </>
  )
}

function SourceCard({ s }: { s: Source }) {
  return (
    <a className={`source ${s.cited ? 'cited' : ''}`} href={s.url} target="_blank" rel="noreferrer">
      <span className="source-n">{s.n}</span>
      <span className="source-body">
        <span className="source-title">{s.title}</span>
        <span className="source-section">{s.section}</span>
      </span>
      {s.kind !== 'content' && <span className={`kind kind-${s.kind}`}>{s.kind}</span>}
    </a>
  )
}
