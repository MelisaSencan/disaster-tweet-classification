import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, LabelList, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { FoldBoxplots } from '../components/FoldBoxplots'
import { ResearchDownloads } from '../components/ResearchDownloads'
import { Heading, SectionTitle, State, Loading } from '../components/ui'
import { useApi } from '../services/api'
import { labelName, models, number } from '../services/content'
import type { Architectures, Artifact, Benchmark, CVReport, ModelId, Performance as ModelPerformance } from '../types'

import { chartGrid, chartInk, chartTooltip, modelStyle } from '../components/chartStyle'

const shortName = (id: ModelId) => id === 'bert_full' ? 'BERT Full' : models[id]?.name ?? String(id)
const metricLabels: Record<string, string> = {
  macro_f1: 'Macro F1', accuracy: 'Accuracy', macro_precision: 'Macro precision', macro_recall: 'Macro recall',
  weighted_precision: 'Weighted precision', weighted_recall: 'Weighted recall', weighted_f1: 'Weighted F1',
  roc_auc_macro: 'Macro ROC-AUC', roc_auc_micro: 'Micro ROC-AUC',
}
const resourceLabels: Record<string, string> = {
  comparable_seconds: 'Training / validation (s)', comparable_cuda_peak_bytes: 'Peak GPU allocation (MiB)',
  total_parameters: 'Total parameters', trainable_parameters: 'Trainable parameters',
  best_checkpoint_bytes: 'Best checkpoint (MiB)', adapter_bytes: 'Adapter (MiB)', deployment_bytes: 'Deployment (MiB)',
}
const score = (value: unknown) => typeof value === 'number' ? value.toFixed(3) : 'N/A'
const resource = (key: string, value: unknown) => typeof value === 'number' ?
  key.endsWith('_bytes') ? (value / 2**20).toFixed(2) : number(value) : 'N/A'
const modelName = (id: string) => models[id as ModelId]?.name || id

function Heatmap({ labels, entry }: { labels: string[]; entry: ModelPerformance }) {
  const [normalized, setNormalized] = useState(true)
  const [cell, setCell] = useState('')
  const matrix = normalized ? entry.metrics.normalized_confusion_matrix : entry.metrics.confusion_matrix
  const max = Math.max(1, ...matrix.flat())
  return <section><div className="field-top"><h3>Confusion matrix</h3><label><input type="checkbox" checked={normalized} onChange={event => setNormalized(event.target.checked)}/> Normalize rows</label></div>
    <p className="muted">Rows: actual labels. Columns: predicted labels.</p>
    <p aria-live="polite">{cell || 'Focus or hover a cell to inspect it.'}</p>
    <div className="table-scroll"><table className="heatmap"><thead><tr><th>Actual / predicted</th>{labels.map((label, i) => <th key={label} title={labelName(label)}>{i + 1}</th>)}</tr></thead>
      <tbody>{matrix.map((row, i) => <tr key={labels[i]}><th>{i + 1}. {labelName(labels[i])}</th>{row.map((value, j) => {
        const description = `Actual ${labelName(labels[i])}; predicted ${labelName(labels[j])}: ${normalized ? value.toFixed(3) : value}`
        return <td key={labels[j]}><button title={description} aria-label={description} onFocus={() => setCell(description)} onMouseEnter={() => setCell(description)} onClick={() => setCell(description)}
          style={{ background: `rgb(36 72 61 / ${.05 + .9 * value / max})`, color: value / max > .63 ? 'white' : '#252824' }}>{normalized ? value.toFixed(2) : value}</button></td>
      })}</tr>)}</tbody></table></div>
  </section>
}

function HoldoutCharts({ entry, model }: { entry: ModelPerformance; model: ModelId }) {
  const color = modelStyle[model].color
  const [curveId, select] = useState('micro')
  const curve = curveId === 'micro' ? entry.metrics.roc.micro : entry.metrics.roc.per_class[curveId]
  const data = entry.history.map(row => ({ Epoch: row.epoch, 'Training loss': row.train_loss, 'Validation loss': row.validation.loss,
    'Training accuracy': row.train_accuracy, 'Validation accuracy': row.validation.accuracy, 'Validation Macro F1': row.validation.macro_f1 }))
  return <div className="detail-grid">
    <section><h3>Multiclass ROC · One-vs-Rest</h3><label htmlFor="curve">ROC category</label><select id="curve" value={curveId} onChange={event => select(event.target.value)}>
      <option value="micro">Micro average</option>{Object.keys(entry.metrics.roc.per_class).map(id => <option key={id} value={id}>{labelName(id)}</option>)}</select>
      {curve ? <div className="chart"><ResponsiveContainer width="100%" height={260}><LineChart data={curve.fpr.map((x,i) => ({x, y: curve.tpr[i]}))}><CartesianGrid vertical={false} stroke={chartGrid} strokeDasharray="2 4"/><XAxis dataKey="x" type="number" domain={[0,1]} label={{value:'False positive rate',position:'insideBottom'}} height={42}/><YAxis domain={[0,1]}/><Tooltip contentStyle={chartTooltip}/><Line dataKey="y" name="True positive rate" stroke={color} dot={false} isAnimationActive={false}/></LineChart></ResponsiveContainer><p>AUC: {score(curve.auc)}</p></div> : <State title="ROC is unavailable for this class"/>}
    </section>
    <section><h3>Per-class F1</h3><div className="chart"><ResponsiveContainer width="100%" height={300}><BarChart layout="vertical" margin={{right: 34}} data={Object.entries(entry.metrics.per_class).map(([id, row]) => ({ Label: labelName(id), F1: row.f1 }))}><YAxis dataKey="Label" type="category" tick={false} width={5}/><XAxis domain={[0,1]} type="number"/><Tooltip contentStyle={chartTooltip}/><Bar dataKey="F1" fill={color} maxBarSize={14} isAnimationActive={false}><LabelList dataKey="F1" position="right" fill={chartInk} fontSize={10} formatter={score}/></Bar></BarChart></ResponsiveContainer></div></section>
    {[['Training and validation loss', ['Training loss', 'Validation loss']], ['Training and validation performance', ['Training accuracy', 'Validation accuracy', 'Validation Macro F1']]].map(([title, keys]) => <section key={String(title)}><h3>{title}</h3><div className="chart"><ResponsiveContainer width="100%" height={240}><LineChart data={data}><CartesianGrid vertical={false} stroke={chartGrid} strokeDasharray="2 4"/><XAxis dataKey="Epoch"/><YAxis/><Tooltip contentStyle={chartTooltip}/><Legend/>{(keys as string[]).map((key,i) => <Line key={key} dataKey={key} stroke={color} strokeDasharray={[undefined, "7 4", "2 4"][i]} isAnimationActive={false}/>)}</LineChart></ResponsiveContainer></div></section>)}
  </div>
}

function FoldCharts({ report }: { report: CVReport }) {
  const entries = Object.entries(report.fold_records) as [ModelId, CVReport['fold_records'][ModelId]][]
  const [metric, setMetric] = useState('macro_f1')
  const metricName = metricLabels[metric]
  const rows = [1, 2, 3, 4, 5].map<{ fold: number } & Partial<Record<ModelId, number>>>(fold => ({
    fold, ...Object.fromEntries(entries.map(([id, data]) => [id, data?.find(row => row.fold === fold)?.[metric]])),
  }))
  const summaryRows = entries.flatMap(([id, data]) => {
    const { mean, std } = report.summary[id]?.[metric] ?? {}
    return typeof mean === 'number' && typeof std === 'number'
      ? [{ id, mean, std, folds: data?.length ?? 0 }] : []
  })
  const boxplots = entries.flatMap(([id, data]) => {
    const scores = rows.flatMap(row => Number.isFinite(row[id]) ? [{ fold: row.fold, value: row[id] as number }] : [])
    return data?.length === 5 && scores.length === 5 ? [{ id, scores }] : []
  })
  const summaryTooltip = (id: ModelId) => {
    const row = summaryRows.find(item => item.id === id)
    return row ? `${modelName(id)} · SD ${row.std.toFixed(4)}` : modelName(id)
  }

  return <div className="fold-evaluation">
    <label htmlFor="fold-metric">Fold metric</label>
    <select id="fold-metric" value={metric} onChange={event => setMetric(event.target.value)}>
      {['macro_f1', 'accuracy', 'macro_precision', 'macro_recall', 'weighted_f1'].map(id =>
        <option key={id} value={id}>{metricLabels[id]}</option>)}
    </select>
    <div className="fold-chart-grid">
      <section><h3>Held-out folds</h3>
        <div className="chart"><ResponsiveContainer width="100%" height={235}>
          <LineChart data={rows} margin={{ top: 14, right: 20, left: 3, bottom: 6 }}>
            <CartesianGrid vertical={false} stroke={chartGrid} strokeDasharray="2 4"/>
            <XAxis dataKey="fold" interval={0} tickFormatter={fold => `Fold ${fold}`} fontSize={11} tickMargin={6} height={30}/>
            <YAxis domain={[0, 1]} width={38} fontSize={11} tickMargin={5}/>
            <Tooltip contentStyle={chartTooltip} labelFormatter={fold => `Fold ${fold}`} formatter={score}/>
            {entries.map(([id]) => {
              const style = modelStyle[id]
              return <Line key={id} dataKey={id} name={modelName(id)} stroke={style.color} strokeWidth={2.5}
                strokeDasharray={style.dash} dot={({ cx, cy, index }) => cx == null || cy == null ? <g key={index}/> :
                  <g key={index} transform={`translate(${cx},${cy})`} fill={style.color} stroke={chartInk} strokeWidth={.7}>
                    {style.marker === 'circle' ? <circle r={3.5}/> : <path d={style.marker === 'square' ? 'M-3.5 -3.5h7v7h-7Z' : style.marker === 'diamond' ? 'M0 -4.5L4.5 0 0 4.5 -4.5 0Z' : 'M0 -4.5L4 3.5H-4Z'}/>}
                  </g>} isAnimationActive={false}/>
            })}
          </LineChart>
        </ResponsiveContainer></div>
      </section>
      <section><h3>Mean and standard deviation</h3>
        {summaryRows.length > 0 ? <div className="chart" data-testid="fold-error-chart"><ResponsiveContainer width="100%" height={235}>
          <BarChart data={summaryRows} margin={{ top: 14, right: 16, left: 3, bottom: 6 }}>
            <CartesianGrid vertical={false} stroke={chartGrid} strokeDasharray="2 4"/>
            <XAxis type="category" dataKey="id" interval={0} tickFormatter={shortName} height={30} fontSize={10} tickMargin={6}/>
            <YAxis domain={[0, 1]} width={38} fontSize={11} tickMargin={5}/>
            <Tooltip contentStyle={chartTooltip} labelFormatter={summaryTooltip} formatter={score}/>
            <Bar dataKey="mean" name="Mean" maxBarSize={58} isAnimationActive={false}>
              {summaryRows.map(row => <Cell key={row.id} fill={modelStyle[row.id].color}/>)}
              <ErrorBar dataKey="std" width={6} stroke={chartInk} strokeWidth={1.5}/>
              <LabelList dataKey="mean" position="top" offset={15} formatter={score} fill={chartInk} fontSize={11}/>
            </Bar>
          </BarChart>
        </ResponsiveContainer></div> : <State title="Fold summaries are unavailable"/>}
      </section>
    </div>
    <ul className="fold-chart-legend" aria-label="Model colors">
      {entries.map(([id]) => <li key={id}><span aria-hidden="true" style={{ backgroundColor: modelStyle[id].color }}/>{modelName(id)}</li>)}
    </ul>
    {summaryRows.length > 0 && <section className="fold-summary">
      <h3>Fold summary</h3>
      <div className="table-scroll"><table aria-label={`${metricName} fold summary`}>
        <thead><tr><th scope="col">Model</th><th scope="col">Folds</th><th scope="col">Mean</th><th scope="col">Sample SD</th></tr></thead>
        <tbody>{summaryRows.map(({ id, folds, mean, std }) => <tr key={id}><th scope="row">{modelName(id)}</th><td>{folds}</td>
          <td>{mean.toFixed(4)}</td><td>{std.toFixed(4)}</td></tr>)}</tbody>
      </table></div>
    </section>}
    <FoldBoxplots series={boxplots} metric={metricName}/>
  </div>
}

export default function Performance() {
  const benchmark = useApi<Artifact<Benchmark>>('benchmark')
  const cv = useApi<Artifact<CVReport>>('cross-validation')
  const { data: architecture } = useApi<Architectures>('architectures')
  const [metric, setMetric] = useState('macro_f1')
  const [choice, setChoice] = useState<ModelId>('textcnn')
  const full = benchmark.data?.data
  const entry = full?.models[choice]
  const base = architecture?.bert_full.trainable_parameters
  const lora = architecture?.bert_lora.trainable_parameters
  return <div className="wrap inner">
    <Heading kicker="Evaluation lab" title="Measuring intelligence." description="Compare the four models on a shared holdout, explore errors by category, and study the compute cost of adaptation."/>
    <section className="research-band"><SectionTitle kicker="Shared holdout" title="Model performance"><p>Macro F1 is the primary metric. It weights every humanitarian category equally.</p></SectionTitle>
    {benchmark.error ? <State title="Benchmark request failed" error><button className="inline-button" onClick={benchmark.retry}>Retry</button></State> : !benchmark.data ? <Loading/> : !full ?
      <State title="Experimental results will be available after training">Complete all four full training runs and export the holdout benchmark to unlock comparison charts, confusion matrices and learning curves.</State> :
      <><label htmlFor="metric">Comparison metric</label><select id="metric" value={metric} onChange={event => setMetric(event.target.value)}>{Object.entries(metricLabels).map(([id,name]) => <option key={id} value={id}>{name}</option>)}</select>
        <div className="chart"><ResponsiveContainer width="100%" height={250}><BarChart data={Object.entries(full.models).map(([id, run]) => ({ id: id as ModelId, Score: run.metrics[metric] }))} margin={{top: 22, right: 12}}>
          <CartesianGrid vertical={false} stroke={chartGrid} strokeDasharray="2 4"/>
          <XAxis type="category" dataKey="id" tickFormatter={shortName} interval={0} fontSize={11}/><YAxis domain={[0,1]} width={36}/>
          <Tooltip contentStyle={chartTooltip} labelFormatter={modelName} formatter={score}/>
          <Bar dataKey="Score" maxBarSize={70} radius={[3, 3, 0, 0]} isAnimationActive={false}>
            {Object.keys(full.models).map(id => <Cell key={id} fill={modelStyle[id as ModelId].color}/>)}
            <LabelList dataKey="Score" position="top" formatter={score} fill={chartInk} fontSize={12}/>
          </Bar></BarChart></ResponsiveContainer></div>
        <div className="table-scroll"><table><thead><tr><th>Metric</th>{Object.keys(full.models).map(id => <th key={id}>{modelName(id)}</th>)}</tr></thead>
          <tbody>{Object.entries(metricLabels).map(([id,name]) => <tr key={id}><th>{name}</th>{Object.values(full.models).map((model,i) => <td key={i}>{score(model.metrics[id])}</td>)}</tr>)}
          {Object.entries(resourceLabels).map(([id,name]) => <tr key={id}><th>{name}</th>{Object.values(full.models).map((model,i) => <td key={i}>{resource(id, model.resources[id])}</td>)}</tr>)}</tbody></table></div>
        {full.latency && <section>
          <h3>Recorded inference latency</h3>
          <p className="muted">{full.latency.gpu} · {full.latency.precision} · batch size {full.latency.batch_size}</p>
          <div className="table-scroll"><table><thead><tr><th>Model</th><th>Load (ms)</th><th>First (ms)</th><th>Warm mean (ms)</th><th>Warm median (ms)</th><th>Samples</th></tr></thead>
            <tbody>{full.latency.models.map(row => <tr key={row.model}><th>{modelName(row.model)}</th>
              {[row.load_ms, row.first_ms, row.warm_mean_ms, row.warm_median_ms].map((value, i) => <td key={i}>{score(value)}</td>)}
              <td>{row.samples}</td></tr>)}</tbody></table></div>
        </section>}
        <div className="model-inspector"><label htmlFor="inspect">Inspect a model</label><select id="inspect" value={choice} onChange={event => setChoice(event.target.value as ModelId)}>{Object.keys(full.models).map(id => <option value={id} key={id}>{modelName(id)}</option>)}</select>
          {entry && <><Heatmap labels={full.labels} entry={entry}/><HoldoutCharts entry={entry} model={choice}/></>}</div></>}
    </section>
    <section id="cross-validation" className="research-band"><SectionTitle kicker="Fold evaluation" title="Stratified five-fold cross-validation"/>
      {cv.error ? <State title="Cross-validation request failed" error><button className="inline-button" onClick={cv.retry}>Retry</button></State> :
        !cv.data ? <Loading/> : cv.data.data ? <FoldCharts report={cv.data.data}/> : <State title="Cross-validation results are pending">The four models use shared fold indices and separate internal validation for checkpoint selection.</State>}
    </section>
    <section className="forest adaptation inset"><SectionTitle kicker="Parameter efficiency" title="Full Fine-Tuning vs. LoRA."/>
      <div className="detail-grid"><div><p>Full Fine-Tuning trainable parameters</p><strong className="giant">{number(typeof base === 'number' ? base : null)}</strong></div><div><p>LoRA trainable parameters</p><strong className="giant">{number(typeof lora === 'number' ? lora : null)}</strong></div></div>
      <p>{typeof base === 'number' && typeof lora === 'number' ? `${(100 * (1-lora/base)).toFixed(2)}% fewer trainable parameters with LoRA.` : 'Parameter counts unavailable.'} Adapter size and full deployment size are measured separately.</p>
      {full?.models.bert_lora && full.models.bert_full && <dl className="specs">
        {Object.entries({macro_f1:'Macro F1 difference',comparable_seconds:'Time difference (s)',comparable_cuda_peak_bytes:'GPU memory difference (MiB)'}).map(([key,label]) => {
          const left = key === 'macro_f1' ? full.models.bert_full?.metrics[key] : full.models.bert_full?.resources[key]
          const right = key === 'macro_f1' ? full.models.bert_lora?.metrics[key] : full.models.bert_lora?.resources[key]
          return <div key={key}><dt>{label} (LoRA minus Full)</dt><dd>{typeof left === 'number' && typeof right === 'number' ? score((right-left)/(key.endsWith('_bytes') ? 2**20 : 1)) : 'N/A'}</dd></div>
        })}</dl>}
    </section>
    <ResearchDownloads benchmark={benchmark.data?.downloads} crossValidation={cv.data?.downloads}/>
  </div>
}
