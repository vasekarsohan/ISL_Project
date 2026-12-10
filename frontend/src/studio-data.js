import { createContext } from 'react';
import { Activity, BarChart3, Cpu, Languages } from 'lucide-react';

export const AppStateContext = createContext(null);

export const NAV_MODULES = [
  { id: 'translator', num: '01', title: 'Live Translator', subtitle: 'Bi-directional Sign ↔ Speech', description: 'Translate between Indian Sign Language and spoken or written English.', icon: Activity },
  { id: 'words', num: '02', title: 'Word Translator', subtitle: 'Individual ISL Signs', description: 'Recognize an isolated ISL sign or animate a supported English word.', icon: Languages },
  { id: 'pipeline', num: '03', title: 'VLM Pipeline', subtitle: 'Multi-modal HCI architecture', description: 'Inspect what runs today and where the planned vision-language model fits.', icon: Cpu },
  { id: 'benchmarks', num: '04', title: 'Dataset & Benchmarks', subtitle: 'ISL corpus & evaluation', description: 'Review the held-out results for the word and phrase models.', icon: BarChart3 },
];

export const RECOGNITION_CLASSES = {
  phrase: ['Go sleep', 'I enjoyed a lot', 'I help you', 'I like you I love you', 'Serve food', 'Speak softly', 'What you do', 'You bad'],
  word: ['Bird', 'Hello', 'Thank you', 'Music'],
};
