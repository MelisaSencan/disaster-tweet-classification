import type { ModelId } from '../types'

export const models: Record<ModelId, { name: string; family: string; description: string; stages: string[][]; tradeoff: string }> = {
  textcnn: { name: 'TextCNN', family: 'Convolutional network', description: 'Detects short phrases and local patterns with parallel convolution filters.', stages: [['Tweet tokenizer', '128-dimensional embedding'], ['Conv1D · k=3', 'Conv1D · k=4', 'Conv1D · k=5'], ['ReLU & masked global max pooling', 'Concatenate · dropout · classifier']], tradeoff: 'Fast parallel feature extraction. Fixed kernel windows emphasize local context.' },
  bilstm: { name: 'BiLSTM', family: 'Recurrent network', description: 'Reads each tweet in both directions to capture context across the sequence.', stages: [['Tweet tokenizer', 'Embedding · packed sequence'], ['Forward LSTM', 'Backward LSTM'], ['Concatenate final states', 'Dropout · classifier']], tradeoff: 'Models sequence order directly. Recurrent steps are less parallel than convolutions.' },
  bert_full: { name: 'BERT Full Fine-Tuning', family: 'Transformer encoder', description: 'Adapts the entire pretrained encoder and a task-specific classification head.', stages: [['WordPiece · attention mask', 'Input embeddings'], ['12 Transformer encoder blocks'], ['Pooled [CLS]', 'Dropout · classifier']], tradeoff: 'Can adapt every encoder layer. Training updates all pretrained weights.' },
  bert_lora: { name: 'BERT LoRA', family: 'Parameter-efficient Transformer', description: 'Learns low-rank updates for attention while keeping the pretrained encoder weights frozen.', stages: [['WordPiece · attention mask', 'Pretrained BERT'], ['Frozen query/value weights', 'Trainable low-rank updates'], ['Pooled [CLS]', 'Trainable classifier']], tradeoff: 'Small trainable state and portable adapters. Inference still needs the original BERT base.' },
}

export const examples: Record<string, [string, string, string]> = {
  caution_and_advice: ['Caution and advice', 'Precautions and practical safety guidance.', 'Avoid the riverside trail tonight. The water is still rising.'],
  displaced_people_and_evacuations: ['Displacement and evacuations', 'Movement away from affected areas and shelter information.', 'Families from Maple Lane can take the 6 pm shuttle to the civic center shelter.'],
  infrastructure_and_utility_damage: ['Infrastructure and utility damage', 'Damage or outages affecting buildings, roads and utilities.', 'The north bridge has cracked and the nearby pumping station is offline.'],
  injured_or_dead_people: ['Injured or deceased people', 'Reports about injuries or fatalities.', 'The clinic says two people were treated for minor injuries after the storm.'],
  missing_or_found_people: ['Missing or found people', 'Reports seeking or locating individuals.', 'Our hiking group is still looking for one member near the east trailhead.'],
  not_humanitarian: ['Non-humanitarian content', 'Text without a humanitarian information focus.', 'The Storms won the volleyball final on Saturday.'],
  other_relevant_information: ['Other relevant information', 'Crisis developments that fall outside the other categories.', 'Rainfall records for this week are now available from the town weather station.'],
  requests_or_urgent_needs: ['Requests or urgent needs', 'Requests for supplies, services or urgent support.', 'The community shelter needs drinking water and blankets before nightfall.'],
  rescue_volunteering_or_donation_effort: ['Rescue, volunteering and donations', 'Rescue operations, volunteering opportunities and donation efforts.', 'Volunteers are collecting sealed food at the library for flood relief.'],
  sympathy_and_support: ['Sympathy and support', 'Expressions of solidarity or emotional support.', 'Thinking of everyone in Oak Valley after last night’s storm.'],
}
export const labelName = (id: string) => examples[id]?.[0] || id.replaceAll('_', ' ')
export const number = (n?: number | null) => n == null ? 'N/A' : n.toLocaleString('en-US')
export const percent = (n: number) => `${(100 * n).toFixed(1)}%`
export const source = 'https://huggingface.co/datasets/QCRI/HumAID-all'
export const projectName = 'Disaster Tweet Classification Using Deep Learning'
