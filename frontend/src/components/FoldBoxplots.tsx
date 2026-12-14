import { chartGrid, chartInk, modelStyle } from './chartStyle'
import { models } from '../services/content'
import type { ModelId } from '../types'

type FoldScore = { fold: number; value: number }
export type BoxplotSeries = { id: ModelId; scores: FoldScore[] }

function quartile(sorted: number[], fraction: number) {
  const index = (sorted.length - 1) * fraction
  const lower = Math.floor(index)
  return sorted[lower] + (sorted[Math.ceil(index)] - sorted[lower]) * (index - lower)
}

function describe(scores: FoldScore[]) {
  const sorted = scores.map(score => score.value).sort((a, b) => a - b)
  const q1 = quartile(sorted, .25)
  const median = quartile(sorted, .5)
  const q3 = quartile(sorted, .75)
  const iqr = q3 - q1
  const inside = sorted.filter(value => value >= q1 - 1.5 * iqr && value <= q3 + 1.5 * iqr)
  return { min: sorted[0], max: sorted[sorted.length - 1], q1, median, q3,
    low: inside[0], high: inside[inside.length - 1] }
}

const format = (n: number) => n.toFixed(4)

export function FoldBoxplots({ series, metric }: { series: BoxplotSeries[]; metric: string }) {
  if (!series.length) return null

  const boxes = series.map(row => ({ ...row, stats: describe(row.scores) }))
  const min = Math.min(...boxes.map(row => row.stats.min))
  const max = Math.max(...boxes.map(row => row.stats.max))
  const padding = Math.max((max - min) * .08, .001)
  const start = Math.max(0, min - padding)
  const end = Math.min(1, max + padding)
  const position = (value: number) => 4 + 92 * (value - start) / (end - start)
  const x = (value: number) => `${position(value)}%`
  const ticks = Array.from({ length: 5 }, (_, i) => start + (end - start) * i / 4)

  return <section className="fold-boxplots" aria-labelledby="fold-boxplot-title">
    <h3 id="fold-boxplot-title">Fold boxplots</h3>
    <p className="muted">Narrowed score axis · {metric} · {format(start)}–{format(end)}. Each point represents one held-out fold.</p>
    <div className="fold-boxplot-grid" data-testid="fold-boxplots">
      {boxes.map(({ id, scores, stats }) => {
        const { min, max, q1, median, q3, low, high } = stats
        const color = modelStyle[id].color
        const outliers = scores.filter(({ value }) => value < low || value > high)
        const tipId = `fold-box-tip-${id}`
        return <div className="fold-boxplot-row" key={id}>
          <span className="fold-boxplot-model">{models[id].name}</span>
          <div className="fold-boxplot-interaction">
            <button type="button" className="fold-boxplot-target" aria-label={`${models[id].name} boxplot statistics`} aria-describedby={tipId}>
              <svg width="100%" height="66" aria-hidden="true">
                {ticks.map(tick => <line key={tick} x1={x(tick)} x2={x(tick)} y1={0} y2={66} stroke={chartGrid}/>)}
                <line x1={x(low)} x2={x(high)} y1={33} y2={33} stroke={chartInk} strokeWidth={1.5}/>
                {[low, high].map((value, i) => <line key={i} x1={x(value)} x2={x(value)} y1={25} y2={41} stroke={chartInk} strokeWidth={1.5}/>)}
                <rect x={x(q1)} y={19} width={`${position(q3) - position(q1)}%`} height={28}
                  fill={color} fillOpacity={.28} stroke={color} strokeWidth={2}/>
                <line x1={x(median)} x2={x(median)} y1={19} y2={47} stroke={chartInk} strokeWidth={2.5}/>
                {scores.map(({ fold, value }, i) => <circle key={fold} cx={x(value)} cy={25 + i * 4}
                  r={3.6} fill={value < low || value > high ? 'var(--paper)' : color} stroke={chartInk} strokeWidth={1.15}/>)}
              </svg>
            </button>
            <div className="fold-boxplot-tooltip" id={tipId} role="tooltip">
              <strong>{models[id].name}</strong>
              <span>{scores.map(({ fold, value }) => `Fold ${fold}: ${format(value)}`).join(' · ')}</span>
              <span>Q1 {format(q1)} · Median {format(median)} · Q3 {format(q3)}</span>
              <span>Min {format(min)} · Max {format(max)} · Whiskers {format(low)}–{format(high)}</span>
              <span>Outliers: {outliers.length ? outliers.map(({ fold, value }) => `fold ${fold} (${format(value)})`).join(', ') : 'None'}</span>
            </div>
          </div>
        </div>
      })}
      <div className="fold-boxplot-axis">
        {ticks.map(tick => <span key={tick} style={{ left: x(tick) }}>{format(tick)}</span>)}
      </div>
    </div>
    <p className="muted">Boxes span Q1–Q3 and the dark line marks the median. Whiskers extend to the last scores within 1.5 × IQR. Hollow points mark outliers.</p>
  </section>
}
