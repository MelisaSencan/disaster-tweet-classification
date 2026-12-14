import { useState } from 'react'
import { ArrowRight, ArrowUpRight } from 'lucide-react'
import { Link } from 'react-router-dom'
import collage from '../assets/relief-collage.svg'
import { Donut } from '../components/Distribution'
import ModelSketch from '../components/ModelSketch'
import { SectionTitle, State } from '../components/ui'
import { useApi } from '../services/api'
import { models, number } from '../services/content'
import type { Artifact, Benchmark, DatasetInfo, Model, ModelId } from '../types'

const stages = [
  ['Raw Tweet', 'Start with an English-language message describing or reacting to a crisis.'],
  ['Preprocessing', 'Normalize links, mentions and whitespace while retaining meaningful text.'],
  ['Tokenization', 'Use a training vocabulary for TextCNN and BiLSTM, or pretrained WordPiece for BERT.'],
  ['Deep Learning', 'Process local phrases, bidirectional sequences or contextual attention.'],
  ['Classification', 'Convert model logits into probabilities for each humanitarian category.'],
]

export default function Overview() {
  const { data, error } = useApi<DatasetInfo>('dataset/overview')
  const { data: modelData } = useApi<Model[]>('models')
  const { data: benchmark } = useApi<Artifact<Benchmark>>('benchmark')
  const [step, select] = useState(0)
  return <>
    <section className="wrap hero redesign-hero">
      <div className="hero-copy">
        <p className="eyebrow accent"><span/>Humanitarian text analysis</p>
        <h1>Disaster Tweet Classification <em>Using Deep Learning</em></h1>
        <p>An academic study of how four models classify English-language crisis messages into humanitarian information categories.</p>
        <div className="actions"><Link className="button primary" to="/analyze">Analyze a Tweet <ArrowUpRight size={17}/></Link>
          <Link className="button quiet" to="/about">Explore the Research <ArrowRight size={17}/></Link></div>
      </div>
      <figure className="relief-figure"><img src={collage} alt="Illustrated floodplain collage with flooded buildings, a bridge and a relief boat"/>
        <figcaption>Representational illustration · original artwork</figcaption></figure>
    </section>
    <div className="wrap overview-study">
      <section className="study-data">
        <SectionTitle kicker="QCRI / HumAID-all" title="The language of a crisis."/>
        {data ? <><Donut info={data}/><p className="study-note">The original corpus contains <strong>{number(data.original_total)}</strong> tweets across <strong>{data.labels.length}</strong> observed categories. Cleaning retains <strong>{number(data.cleaned_total)}</strong> tweets.</p></> :
          <State title={error ? 'Dataset analytics unavailable' : 'Loading category distribution'}/>}
        <Link className="text-link" to="/dataset">Explore dataset analytics <ArrowUpRight size={16}/></Link>
      </section>
      <section className="study-method">
        <SectionTitle kicker="Methodology" title="From text to category."/>
        <div className="flow">
          <svg viewBox="0 0 100 300" preserveAspectRatio="none" aria-hidden><path d="M37 26C37 52 73 58 73 86S22 114 22 146 68 177 68 205 38 235 38 270" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="3 4"/></svg>
          {stages.map(([name], i) => <button type="button" key={name} className={step === i ? 'selected' : ''} style={{ '--shift': [37,73,22,68,38][i] } as React.CSSProperties} onFocus={() => select(i)} onMouseEnter={() => select(i)} onClick={() => select(i)} aria-pressed={step === i}><span>{i+1}</span>{name}</button>)}
        </div>
        <p className="flow-explanation" aria-live="polite"><strong>{stages[step][0]}</strong> {stages[step][1]}</p>
      </section>
    </div>
    <section className="wrap section-space research-models">
      <SectionTitle kicker="Model configurations" title="Four approaches to classification."/>
      <div className="model-drawings">{(Object.entries(models) as [ModelId, typeof models[ModelId]][]).map(([id, model]) => {
        const status = modelData?.find(row => row.id === id)
        return <Link key={id} to={`/architecture#${id}`} className={`model-drawing ${id}`}>
          <ModelSketch id={id}/><small>{model.family}</small><h3>{model.name} <ArrowUpRight size={16}/></h3>
          <p>{model.description}</p><span>{number(status?.trainable_parameters)} trainable · {status?.development ? 'Development checkpoint' : status?.status || 'Checking checkpoint'}</span>
        </Link>
      })}</div>
    </section>
    <section className="wrap measuring">
      <SectionTitle kicker="Evaluation" title="A shared research protocol."><p>Macro F1, stratified {data?.folds ?? 5}-fold cross-validation and the resource cost of full fine-tuning versus LoRA.</p></SectionTitle>
      <div><State title={benchmark?.available ? 'Holdout results are available' : 'Experimental results will be available after training'}><p>Evaluation uses a shared holdout and validation-selected checkpoints.</p></State><Link className="text-link" to="/performance">See the evaluation protocol <ArrowRight size={17}/></Link></div>
    </section>
  </>
}
