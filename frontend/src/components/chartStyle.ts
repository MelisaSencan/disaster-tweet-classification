import type { ModelId } from '../types'

export const modelStyle = {
  textcnn: { color: '#A63D2D', dash: '', marker: 'circle' },
  bilstm: { color: '#BD9149', dash: '7 4', marker: 'square' },
  bert_full: { color: '#24483D', dash: '10 4 2 4', marker: 'diamond' },
  bert_lora: { color: '#81967B', dash: '2 4', marker: 'triangle' },
} as const satisfies Record<ModelId, { color: string; dash: string; marker: string }>

export const chartGrid = '#d8ccba'
export const chartInk = '#252824'
export const chartTooltip = { backgroundColor: '#fbf5e9', borderColor: chartGrid, color: chartInk, fontSize: 12 }
