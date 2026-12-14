import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Donut } from '../components/Distribution'
import { Histogram } from '../components/Histogram'
import { Heading, Loading, SectionTitle, State } from '../components/ui'
import { apiUrl, useApi } from '../services/api'
import { examples, labelName, number, source } from '../services/content'
import type { DatasetInfo } from '../types'

export default function Dataset() {
  const { data, error, retry } = useApi<DatasetInfo>('dataset/distribution')
  const [selected, select] = useState('')
  const category = selected || data?.labels[0] || ''
  const info = data?.distribution[category]
  return <div className="wrap inner">
    <Heading kicker="Corpus study / QCRI" title="The HumAID dataset." description="An English-language dataset of human-annotated tweets from natural disasters, with ten observed information categories."/>
    <a className="text-link" href={source}>Open the Hugging Face dataset <ArrowUpRight size={17}/></a>
    {error ? <State title="Dataset analytics unavailable" error><button className="inline-button" onClick={retry}>Retry</button></State> : !data ? <Loading/> : <>
      <div className="data-lead"><div><span className="eyebrow">Original corpus</span><strong>{number(data.original_total)}</strong></div>
        <div><span className="eyebrow">Cleaned corpus</span><strong>{number(data.cleaned_total)}</strong></div>
        <div><span className="eyebrow">Duplicate rows removed</span><strong>{number(data.removed_duplicates)}</strong></div></div>
      <section className="detail-grid">
        <div><SectionTitle kicker="Original corpus" title="Category distribution"/><Donut info={data}/></div>
        <div className="sand inset"><SectionTitle kicker="Research finding" title="Class imbalance"/>
          {data.imbalance.largest_to_smallest_ratio && <strong className="giant">{data.imbalance.largest_to_smallest_ratio.toFixed(1)}×</strong>}
          <p>Ratio of {labelName(data.imbalance.largest_class || 'the largest class')} to {labelName(data.imbalance.smallest_class || 'the smallest class')}. Macro F1 gives each class equal weight.</p>
          <h3>Split sizes</h3>
          {([['Original', data.original_splits], ['Cleaned', data.cleaned_splits]] as const).map(([name, splits]) =>
            <div className="split-figure" key={name}><span>{name}</span><div aria-label={`${name} split proportions`}>
              {Object.entries(splits).map(([split, count], index) => <span key={split} style={{ flexGrow: count, background: ['#263d35','#a63d2f','#ad8754'][index] }} title={`${split}: ${number(count)}`}/>)}
            </div></div>)}
          <table><thead><tr><th>Split</th><th>Original</th><th>Cleaned</th></tr></thead><tbody>
            {Object.entries(data.original_splits).map(([name, size]) => <tr key={name}><th>{name}</th><td>{number(size)}</td><td>{number(data.cleaned_splits[name])}</td></tr>)}</tbody></table>
        </div>
      </section>
      <section className="detail-grid section-space">
        <div><SectionTitle kicker="Length profile" title="How long are the tweets?"><p>Counts are measured before cleaning using whitespace-separated words.</p></SectionTitle>
          {data.histogram?.length ? <Histogram rows={data.histogram}/> : <State title="Length histogram unavailable"/>}
          <p>Median length: {number(data.lengths.whitespace_tokens?.['50%'])} words.</p>
        </div>
        <div className="inset white"><SectionTitle kicker="Label explorer" title="Inside a category"/>
          <label htmlFor="category">Select a category</label><select id="category" value={category} onChange={event => select(event.target.value)}>
            {data.labels.map(label => <option key={label} value={label}>{labelName(label)}</option>)}</select>
          <h3>{labelName(category)}</h3><p>{examples[category]?.[1]}</p><p>{number(info?.count)} tweets · {info?.percent_of_labeled_rows.toFixed(2) ?? 'N/A'}% of the original corpus</p>
          <blockquote><span className="eyebrow">Synthetic example</span><p>{examples[category]?.[2]}</p></blockquote>
        </div>
      </section>
      {!!data.downloads?.length && <section className="research-band"><h2>Download dataset figures</h2>
        <div className="jump-links">{data.downloads.map(name => <a key={name} href={apiUrl(`figures/dataset/${name}`)}>{name.replaceAll('_',' ')}<ArrowUpRight size={15}/></a>)}</div>
      </section>}
      <State title="Dataset licensing remains unresolved">Hugging Face metadata identifies CC BY-NC-SA 4.0, while the licensing section lists CC BY-NC 4.0. Original QCRI terms could not be confirmed. Category examples shown here are synthetic.</State>
    </>}
  </div>
}
