import { Heading } from '../components/ui'
import { projectName, source } from '../services/content'

const sections = [
  ['overview', 'Project overview', 'This project studies whether a tweet about a disaster can be assigned to a useful humanitarian information category. It is an academic research prototype.'],
  ['problem', 'Problem definition', 'During crises, useful reports arrive among expressions of support, unrelated conversation and unverified information. Labeling them consistently is difficult, particularly for rare categories.'],
  ['objectives', 'Research objectives', 'Compare four text classifiers under a common protocol, examine rare-category performance and measure the cost of full versus parameter-efficient fine-tuning.'],
  ['related', 'Related research', 'HumAID provides the original annotation framework. TextCNN, bidirectional recurrence, BERT and LoRA motivate the four model configurations.'],
  ['data', 'Dataset information', 'The project uses QCRI/HumAID-all. Ten categories are observed in the pinned release. The application shares aggregate statistics and synthetic examples. The dataset card gives conflicting license descriptions.'],
  ['method', 'Proposed methodology', 'Clean exact and normalized duplicates across splits. Fit learned vocabularies and class weights from the active training partition. Reuse the pretrained tokenizer for both BERT variants.'],
  ['models', 'Deep learning models', 'TextCNN captures local phrases, BiLSTM examines both sequence directions, and BERT uses self-attention. The two BERT configurations start from the same pretrained revision.'],
  ['adaptation', 'Adaptation techniques', 'Full Fine-Tuning updates all parameters. LoRA updates low-rank attention matrices and the classification head while keeping the base frozen.'],
  ['evaluation', 'Evaluation methodology', 'Select checkpoints by validation Macro F1. Evaluate on a shared cleaned holdout with class-level metrics and probability-based one-vs-rest ROC-AUC.'],
  ['cv', 'Stratified five-fold cross-validation', 'Use five aligned folds from cleaned training data. Select each fold checkpoint on an internal validation split before scoring its outer held-out fold.'],
  ['technology', 'Technologies', 'React, TypeScript and Recharts power the interface. FastAPI serves predictions and result artifacts from PyTorch, Hugging Face Transformers, PEFT and scikit-learn.'],
  ['limitations', 'Project limitations', 'The corpus represents particular disaster events and English-language tweets. Softmax confidence is uncalibrated. The prototype should never be the sole basis for emergency intervention or response decisions.'],
]

export default function About() {
  return <div className="wrap inner"><Heading kicker="Research statement" title={projectName} description="A comparative study of deep learning for humanitarian text classification during disasters."/>
    <div className="article-layout"><aside><p className="eyebrow">Contents</p>{sections.map(([id, name]) => <a href={`#${id}`} key={id}>{name}</a>)}<a href="#references">References</a></aside>
      <article>{sections.map(([id, name, text]) => <section id={id} key={id}><h2>{name}</h2><p>{text}</p></section>)}
        <section id="references"><h2>References</h2><ul className="reference-list">
          <li><a href="https://doi.org/10.1609/icwsm.v15i1.18116">Alam et al. (2021). HumAID: Human-Annotated Disaster Incidents Data from Twitter with Deep Learning Benchmarks.</a></li>
          <li><a href="https://aclanthology.org/D14-1181/">Kim (2014). Convolutional Neural Networks for Sentence Classification.</a></li>
          <li><a href="https://aclanthology.org/N19-1423/">Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.</a></li>
          <li><a href="https://arxiv.org/abs/2106.09685">Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models.</a></li>
          <li><a href={source}>QCRI / HumAID-all dataset card.</a></li>
        </ul></section>
        <section className="sand inset"><h2>Academic details</h2><p>Editable presentation placeholders. Entries remain in this page session.</p>
          {['Student names', 'University', 'Course'].map(label => <label className="academic-field" key={label}>{label}<input placeholder={`Enter ${label.toLowerCase()}`}/></label>)}
        </section>
      </article>
    </div>
  </div>
}
