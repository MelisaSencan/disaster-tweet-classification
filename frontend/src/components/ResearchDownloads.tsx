import { Archive, ChevronDown, Download } from 'lucide-react'
import { apiUrl } from '../services/api'

const models = [
  ['textcnn', 'TextCNN'], ['bilstm', 'BiLSTM'],
  ['bert_full', 'BERT Full Fine-Tuning'], ['bert_lora', 'BERT LoRA'],
] as const

const groups = [
  { title: 'Holdout Test Results', kind: 'benchmark', figures: [
    ['accuracy', 'Model accuracy'], ['macro_scores', 'Macro precision, recall and F1'],
    ['weighted_scores', 'Weighted precision, recall and F1'], ['per_class_f1', 'F1 by category'],
  ] },
  { title: 'Confusion Matrices', kind: 'benchmark', figures: models.flatMap(([id, label]) => [
    [`${id}_confusion_matrix`, `${label} — counts`],
    [`${id}_normalized_confusion_matrix`, `${label} — row-normalized`],
  ]) },
  { title: 'ROC Curves', kind: 'benchmark', figures: models.map(([id, label]) => [`${id}_roc`, `${label} — one-vs-rest ROC`]) },
  { title: 'Training Analysis', kind: 'benchmark', figures: [
    ...models.flatMap(([id, label]) => [
      [`${id}_loss`, `${label} — training and validation loss`],
      [`${id}_performance`, `${label} — training and validation scores`],
    ]),
    ['parameters', 'Total and trainable parameters'], ['training_time', 'Training and validation time'],
    ['gpu_memory', 'Peak GPU memory'], ['checkpoint_size', 'Checkpoint and deployment size'],
  ] },
  { title: 'Cross-Validation Results', kind: 'cross-validation', figures: [
    ['accuracy', 'Mean accuracy across folds'], ['macro_f1', 'Mean macro F1 across folds'],
    ['fold_performance', 'Macro F1 by fold'], ['mean_standard_deviation', 'Mean and standard deviation by metric'],
    ['boxplots', 'Distribution of fold scores'], ['per_class', 'Mean F1 by category'],
  ] },
] as const

const formats = ['png', 'pdf'] as const

export function ResearchDownloads({ benchmark = [], crossValidation = [] }: {
  benchmark?: string[]
  crossValidation?: string[]
}) {
  const available = { benchmark: new Set(benchmark), 'cross-validation': new Set(crossValidation) }
  const sections = groups.map(group => ({
    ...group,
    figures: group.figures.filter(([stem]) => formats.some(format => available[group.kind].has(`${stem}.${format}`))),
  })).filter(group => group.figures.length)
  const count = sections.reduce((total, group) => total + group.figures.length, 0)
  if (!count) return null

  return <section id="research-downloads" className="research-band research-downloads" aria-labelledby="research-downloads-title">
    <div className="research-downloads-header">
      <h2 id="research-downloads-title">Download research figures</h2>
      <a className="research-archive-link" href={apiUrl('research-figures.zip')}><Archive size={17} aria-hidden="true"/> Download all (ZIP)</a>
    </div>
    {sections.map(({ title, kind, figures }) => <details key={title}>
      <summary><ChevronDown size={17} aria-hidden="true"/><span>{title}</span><small>{figures.length} {figures.length === 1 ? 'figure' : 'figures'}</small></summary>
      <ul>{figures.map(([stem, label]) => <li key={stem}>
        <span>{label}</span>
        <div className="research-formats">
          {formats.filter(format => available[kind].has(`${stem}.${format}`)).map(format => <a
            key={format} href={apiUrl(`figures/${kind}/${stem}.${format}`)}
            aria-label={`Download ${label} (${format.toUpperCase()})`}>
            <Download size={13} aria-hidden="true"/>{format.toUpperCase()}
          </a>)}
        </div>
      </li>)}</ul>
    </details>)}
  </section>
}
