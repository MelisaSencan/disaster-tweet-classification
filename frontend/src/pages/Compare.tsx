import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { CategoryChart, InferenceChart } from '../components/ComparisonCharts'
import { TweetInput } from '../components/TweetInput'
import { Heading, Loading, State } from '../components/ui'
import { ranked, scoreNote } from '../components/Prediction'
import { api, useApi } from '../services/api'
import { labelName, percent } from '../services/content'
import type { ComparisonItem, Model } from '../types'

export default function Compare() {
  const inventory = useApi<Model[]>('models')
  const [text, setText] = useState('')
  const [items, setItems] = useState<ComparisonItem[]>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const active = items?.flatMap(item => item.prediction ? [{ model: item.model, prediction: item.prediction }] : []) || []
  const votes = active.reduce<Record<string, number>>((counts, {prediction}) => {
    counts[prediction.category] = (counts[prediction.category] || 0) + 1
    return counts
  }, {})
  async function compare() {
    setBusy(true); setItems(undefined); setError('')
    try { setItems((await api<{ models: ComparisonItem[] }>('compare', undefined, { text })).models) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Comparison failed.') }
    finally { setBusy(false) }
  }
  return <div className="wrap inner">
    <Heading kicker="Comparative analysis" title="One tweet, four perspectives." description="Compare how convolutional, recurrent and Transformer models interpret the same message."/>
    <div className="work-grid compare-intro">
      <form className="work-panel" onSubmit={event => { event.preventDefault(); void compare() }}>
        <TweetInput text={text} onChange={setText}/><button className="button primary" disabled={!text.trim() || busy || !inventory.data?.some(model => model.available)}>Compare Models <ArrowUpRight size={17}/></button>
      </form>
      <div className="compare-availability"><p className="eyebrow">Model availability</p>
        {inventory.error && <State title="Cannot reach the API" error><button className="inline-button" onClick={inventory.retry}>Retry connection</button></State>}
        {!inventory.data && !inventory.error && <Loading/>}
        {inventory.data?.map(model => <div className="line-item" key={model.id}><strong>{model.name}</strong><span className="muted">{model.development ? 'Development checkpoint' : model.status}</span></div>)}
      </div>
    </div>
    {busy && <Loading text="Running available models sequentially…"/>}
    {error && <State title="Comparison failed" error>{error}</State>}
    {items && <section className="section-space"><h2>Prediction differences</h2>
      <div className="table-scroll"><table><thead><tr><th>Model</th><th>Prediction</th><th>Confidence</th><th>Top three</th><th>Inference</th></tr></thead>
      <tbody>{items.map(({ model, prediction, error }) => <tr key={model.id}><th>{model.name}</th>
        {prediction ? <><td>{labelName(prediction.category)}</td><td>{percent(prediction.confidence)}</td>
          <td>{ranked(prediction).slice(0, 3).map(([id, p]) => <div key={id}>{labelName(id)} · {percent(p)}</div>)}</td><td>{prediction.inference_ms.toFixed(1)} ms</td></> :
          <td colSpan={4}>{error || model.status}</td>}
      </tr>)}</tbody></table></div>
      {!!active.length && <div className="detail-grid comparison-charts">
        <section><h3>Model agreement</h3><p>{active.length === 1 ? 'One model returned a prediction.' : Object.keys(votes).length === 1 ? 'Available models predict the same category.' : 'Available models predict different categories.'} Agreement does not establish correctness.</p>
          {Object.entries(votes).map(([category, votes]) => <div className="line-item" key={category}>{labelName(category)} <strong>{votes} / {active.length}</strong></div>)}
          <h3>Inference time</h3><InferenceChart results={active}/>
        </section>
        <section><h3>Category probabilities</h3><p>{scoreNote}</p><CategoryChart results={active}/></section>
      </div>}
    </section>}
  </div>
}
