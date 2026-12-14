import { ArrowDown, ArrowUpRight } from 'lucide-react'
import ModelSketch from '../components/ModelSketch'
import { Heading, SectionTitle, State } from '../components/ui'
import { useApi } from '../services/api'
import { models, number } from '../services/content'
import type { Architectures, ModelId } from '../types'

function Diagram({ stages }: { stages: string[][] }) {
  return <div className="diagram" role="img" aria-label={stages.map(stage => stage.join(' and ')).join(' then ')}>
    {stages.map((stage, i) => <div key={stage.join()}>{i > 0 && <ArrowDown size={18} className="diagram-arrow" aria-hidden/>}
      <div className="diagram-row">{stage.map(node => <span key={node}>{node}</span>)}</div></div>)}
  </div>
}

export default function Architecture() {
  const { data, error } = useApi<Architectures>('architectures')
  return <div className="wrap inner">
    <Heading kicker="Model design" title="Four ways to read a tweet." description="Trace the path from token IDs to a distribution over humanitarian categories. Each model uses the same label order."/>
    <div className="jump-links">{Object.entries(models).map(([id, item]) => <a href={`#${id}`} key={id}>{item.name}<ArrowUpRight size={15}/></a>)}</div>
    {error && <State title="Architecture metadata unavailable" error>{error}</State>}
    {Object.entries(models).map(([key, item]) => {
      const id = key as ModelId
      const meta = data?.[id]
      const val = (key: string) => typeof meta?.[key] === 'number' ? meta[key] as number : undefined
      const seq = val('max_length')
      const embed = val('embedding_dim') ?? val('hidden_size')
      const hidden = val('hidden_dim')
      const filters = val('filters_per_kernel')
      const kernels = meta?.kernel_sizes
      const middle = id === 'textcnn' && seq && filters && Array.isArray(kernels) ?
        kernels.map(k => `[B, ${filters}, ${seq - Number(k) + 1}]`).join(' / ') :
        id === 'bilstm' && hidden ? `[2 × ${val('num_layers')}, B, ${hidden}]` :
        seq && embed ? `[B, ${seq}, ${embed}]` : 'N/A'
      return <section id={id} key={id} className="architecture-row">
        <div><SectionTitle kicker={item.family} title={item.name}><p>{item.description}</p></SectionTitle>
          <dl className="specs">
            <div><dt>Input IDs</dt><dd>[B, {seq ?? 'L'}]</dd></div><div><dt>Embedding</dt><dd>[B, {seq ?? 'L'}, {embed ?? 'E'}]</dd></div>
            <div><dt>{id === 'textcnn' ? 'Conv1D outputs' : id === 'bilstm' ? 'Hidden states' : 'Encoder output'}</dt><dd>{middle}</dd></div>
            <div><dt>Classifier logits</dt><dd>[B, {val('classes') ?? 'C'}]</dd></div>
            <div><dt>Total parameters</dt><dd>{number(val('total_parameters'))}</dd></div>
            <div><dt>Trainable parameters</dt><dd>{number(val('trainable_parameters'))}</dd></div>
          </dl><p>{item.tradeoff}</p><small className="muted">B denotes batch size.</small>
        </div><div className="architecture-art"><ModelSketch id={id}/><Diagram stages={item.stages}/></div>
      </section>
    })}
    <section className="forest adaptation inset"><SectionTitle kicker="Adaptation" title="Which weights can change?"/>
      <div className="detail-grid"><div><h3>Full Fine-Tuning</h3><div className="adapt-line"><span style={{width:'100%'}}/></div><p>All encoder and classification weights are trainable.</p></div>
        <div><h3>LoRA</h3><div className="adapt-line frozen"><span style={{width: data?.bert_lora.trainable_parameters && data.bert_lora.total_parameters ? `${100 * Number(data.bert_lora.trainable_parameters) / Number(data.bert_lora.total_parameters)}%` : '0%'}}/></div>
        <p>Frozen base weights are shown in sand. Terracotta identifies the trainable fraction.</p></div></div>
      <p className="formula">W = W₀ + (α/r) BA</p><p>Small matrices A and B update attention projections without changing W₀.</p>
      <p>Rank {number(Number(data?.bert_lora.rank) || null)} · alpha {number(Number(data?.bert_lora.alpha) || null)} · dropout {data?.bert_lora.dropout ?? 'N/A'} · {Array.isArray(data?.bert_lora.target_modules) ? data.bert_lora.target_modules.join(', ') : 'N/A'}</p>
    </section>
  </div>
}
