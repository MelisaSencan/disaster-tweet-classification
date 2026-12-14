import { useRef } from 'react'
import { X } from 'lucide-react'
import { examples } from '../services/content'

export function TweetInput({ text, onChange }: { text: string; onChange: (value: string) => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  return <div className="tweet-input">
    <div className="field-top"><label htmlFor="tweet">Tweet text</label><button className="inline-button" type="button" onClick={() => dialog.current?.showModal()}>Choose a synthetic example</button></div>
    <textarea id="tweet" value={text} onChange={event => onChange(event.target.value)} maxLength={280}
      placeholder="Paste an English-language tweet here…" rows={7}/>
    <div className="field-top"><button className="inline-button muted" type="button" disabled={!text} onClick={() => onChange('')}>Clear input</button><span className="muted">{text.length} / 280</span></div>
    <dialog ref={dialog} aria-labelledby="example-title"><div className="field-top">
      <h2 id="example-title">Synthetic examples</h2><button type="button" aria-label="Close examples" className="icon-button" onClick={() => dialog.current?.close()}><X/></button>
    </div><div className="sample-list">{Object.entries(examples).map(([id, [name, , tweet]]) =>
      <button type="button" key={id} onClick={() => { onChange(tweet); dialog.current?.close() }}><strong>{name}</strong><span>{tweet}</span></button>)}</div></dialog>
  </div>
}
