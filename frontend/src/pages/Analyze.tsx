import { useEffect, useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Heading, Loading, State } from '../components/ui'
import { ProbabilityBars, ranked, scoreNote } from '../components/Prediction'
import { TweetInput } from '../components/TweetInput'
import { api, useApi } from '../services/api'
import { labelName, models, percent } from '../services/content'
import type { Model, ModelId, Prediction } from '../types'

export default function Analyze() {
  const inventory = useApi<Model[]>('models')
  const [text, setText] = useState('')
  const [selected, choose] = useState<ModelId>('textcnn')
  const [busy, setBusy] = useState(false)
  const [prediction, setPrediction] = useState<Prediction>()
  const [error, setError] = useState('')
  useEffect(() => {
    if (inventory.data && !inventory.data[0]?.available) {
      const first = inventory.data.find(model => model.available)
      if (first) choose(first.id)
    }
  }, [inventory.data])
  const model = inventory.data?.find(row => row.id === selected)
  async function analyze() {
    setBusy(true); setPrediction(undefined); setError('')
    try { setPrediction(await api<Prediction>('predict', undefined, { text, model_id: selected })) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Prediction failed.') }
    finally { setBusy(false) }
  }
  return <div className="wrap inner">
    <Heading kicker="Analysis workspace" title="Analyze a tweet." description="Explore which humanitarian category an English-language crisis message most closely resembles."/>
    <div className="work-grid">
      <form onSubmit={event => { event.preventDefault(); void analyze() }} className="work-panel">
        <TweetInput text={text} onChange={setText}/>
        <fieldset><legend>Classification model</legend><div className="model-options">
          {Object.entries(models).map(([id, option]) => {
            const availability = inventory.data?.find(item => item.id === id)
            return <label key={id}><input type="radio" name="model" checked={id === selected} onChange={() => choose(id as ModelId)}/>
              <span>{option.name}</span><small>{availability?.available ? 'Available' : 'Checkpoint unavailable'}</small>
            </label>
          })}
        </div></fieldset>
        <p className="muted">{models[selected].description}</p>
        {model && <p className={model.available ? 'status ready' : 'status'}>{model.development ? 'Development checkpoint' : model.status}</p>}
        {inventory.error && <State title="Cannot reach the API" error><button type="button" className="inline-button" onClick={inventory.retry}>Retry connection</button></State>}
        <button className="button primary" disabled={!text.trim() || !model?.available || busy}>Analyze Tweet <ArrowUpRight size={17}/></button>
      </form>
      <section className="analysis-result" aria-label="Analysis result" aria-busy={busy}>
        {busy ? <Loading text="Analyzing your tweet…"/> : error ? <State title="Analysis failed" error>{error}</State> : prediction ?
          <><p className="eyebrow">Predicted category</p><h2>{labelName(prediction.category)}</h2>
            <div className="result-meta"><strong>{percent(prediction.confidence)} confidence</strong><span>{models[prediction.model_id].name} · {prediction.inference_ms.toFixed(1)} ms</span></div>
            <p className="muted">{scoreNote}</p>
            <h3>Top three predictions</h3><ol>{ranked(prediction).slice(0, 3).map(([id, p]) => <li key={id}>{labelName(id)} · {percent(p)}</li>)}</ol>
            <h3>All category probabilities</h3><ProbabilityBars prediction={prediction}/><p className="toast" role="status">Analysis complete</p></> :
          <State title={model?.available ? 'Your analysis will appear here' : 'A checkpoint is required'}><p>{model?.available ? 'Add text and run the selected classifier to see its scores.' : 'Select an available model or configure a trained checkpoint.'}</p></State>}
      </section>
    </div>
  </div>
}
