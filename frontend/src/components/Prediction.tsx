import { motion, useReducedMotion } from 'framer-motion'
import type { Prediction } from '../types'
import { labelName, percent } from '../services/content'

export const ranked = (prediction: Prediction) => Object.entries(prediction.probabilities).sort((a, b) => b[1] - a[1])
export const scoreNote = 'Softmax confidence is uncalibrated and does not measure real-world reliability.'

export function ProbabilityBars({ prediction }: { prediction: Prediction }) {
  const reduce = useReducedMotion()
  return <div className="probability-list">{ranked(prediction).map(([id, probability]) =>
    <div key={id}><div className="field-top"><span>{labelName(id)}</span><strong>{percent(probability)}</strong></div>
      <div className="probability-track"><motion.span initial={reduce ? false : { width: 0 }} animate={{ width: percent(probability) }} transition={{ duration: reduce ? 0 : .4 }}/></div>
    </div>)}</div>
}
