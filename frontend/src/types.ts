export type ModelId = 'textcnn' | 'bilstm' | 'bert_full' | 'bert_lora'
export interface Model {
  id: ModelId; name: string; available: boolean; status: string; development: boolean
  total_parameters: number | null; trainable_parameters: number | null
}
export interface DatasetInfo {
  name: string; source: string; original_total: number | null; cleaned_total: number | null
  removed_duplicates: number | null; labels: string[]; folds: number
  original_splits: Record<string, number>; cleaned_splits: Record<string, number>
  distribution: Record<string, { count: number; percent_of_labeled_rows: number; split_counts: Record<string, number> }>
  downloads?: string[]
  histogram?: { range: string; count: number }[]
  imbalance: { largest_to_smallest_ratio?: number; largest_class?: string; smallest_class?: string }
  lengths: Record<string, Record<string, number>>
}
export interface Prediction {
  model_id: ModelId; category: string; confidence: number; inference_ms: number
  probabilities: Record<string, number>; development: boolean
}
export interface ComparisonItem { model: Model; prediction: Prediction | null; error: string | null }
export interface Health { status: string; mode: string; notice: string | null }
export type Architectures = Record<ModelId, Record<string, number | string[] | number[] | null>>
export interface Curve { auc: number; fpr: number[]; tpr: number[] }
export interface Performance {
  metrics: Record<string, unknown> & {
    per_class: Record<string, { f1: number; precision: number; recall: number; support: number }>
    confusion_matrix: number[][]; normalized_confusion_matrix: number[][]
    roc: { per_class: Record<string, Curve | null>; micro: Curve }
  }
  resources: Record<string, number | boolean | string | null>
  history: { epoch: number; train_loss: number; train_accuracy: number; validation: Record<string, number> }[]
}
export interface Benchmark {
  labels: string[]; models: Partial<Record<ModelId, Performance>>
  latency?: { gpu: string; precision: string; batch_size: number; models: {
    model: ModelId; load_ms: number; first_ms: number; warm_mean_ms: number; warm_median_ms: number; samples: number
  }[] }
}
export interface CVReport {
  completed_folds: Partial<Record<ModelId, number>>
  fold_records: Partial<Record<ModelId, ({ fold: number } & Record<string, number>)[]>>
  summary: Partial<Record<ModelId, Record<string, { mean: number | null; std: number | null }>>>
}
export interface Artifact<T> { available: boolean; data: T | null; downloads: string[] }
