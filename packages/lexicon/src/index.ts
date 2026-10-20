export { lexicon, signIdOf, isSlot, GIF_SOURCE, INCLUDE_SOURCE, type Sign, type Phrase } from "./data.ts";
export { normalize, similarity } from "./text.ts";
export { phraseToIr, phraseFrame, inferFrame, newUtteranceId } from "./ir.ts";
export { planText, FUZZY_MIN, type PlanResult } from "./planner.ts";
export { translateSigns, ABSTAIN_BELOW, type RecognisedSign, type Translation } from "./translator.ts";
