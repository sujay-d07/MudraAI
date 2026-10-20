// Raw landmark layout stored next to the encoded features (array "raw" in each .npz), so a new feature spec
// can be computed without re-running MediaPipe. Shared by the browser extractor and the converters.
export const RAW_PARTS = [
  ["pose", 33, 4],
  ["left_hand", 21, 3],
  ["right_hand", 21, 3],
  ["face", 478, 3],
  ["blendshapes", 52, 1],
] as const;
export const RAW_DIM = RAW_PARTS.reduce((a, [, n, d]) => a + n * d, 0);
