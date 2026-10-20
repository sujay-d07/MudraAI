// Rest-pose segmentation (ARCHITECTURE.md §0 gap 4), two levels:
//  - hands appear                         → "sign_start"
//  - hands down/out for signGapMs         → "sign_end"       (a word boundary)
//  - hands down/out for utteranceMs total → "utterance_end"  (the sentence is finished)
// The explicit Done button always works too; this only removes the need to press it.

export type SegmenterEvent = "sign_start" | "sign_end" | "utterance_end" | null;

export class RestPoseSegmenter {
  signGapMs: number;
  utteranceMs: number;
  private readonly startFrames: number;
  private inSign = false;
  private inUtterance = false;
  private presentRun = 0;
  private lastSeenMs = 0;

  constructor(signGapMs = 350, utteranceMs = 1500, startFrames = 3) {
    this.signGapMs = signGapMs;
    this.utteranceMs = utteranceMs;
    this.startFrames = startFrames;
  }

  get signing(): boolean {
    return this.inSign;
  }

  /** Feed one frame. Returns an event on transitions. */
  push(handsVisible: boolean, nowMs: number): SegmenterEvent {
    if (handsVisible) {
      this.lastSeenMs = nowMs;
      this.presentRun++;
      if (!this.inSign && this.presentRun >= this.startFrames) {
        this.inSign = true;
        this.inUtterance = true;
        return "sign_start";
      }
      return null;
    }
    this.presentRun = 0;
    const gap = nowMs - this.lastSeenMs;
    if (this.inSign && gap >= this.signGapMs) {
      this.inSign = false;
      return "sign_end";
    }
    if (!this.inSign && this.inUtterance && gap >= this.utteranceMs) {
      this.inUtterance = false;
      return "utterance_end";
    }
    return null;
  }

  reset(): void {
    this.inSign = false;
    this.inUtterance = false;
    this.presentRun = 0;
  }
}
