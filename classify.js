// Rule-based hand-shape classifier over MediaPipe's 21 hand landmarks.
// Returns { pattern: "TIMRP" bits (thumb..pinky extended), key: gesture key | null }.
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const cos = (a, b, c, d) => {
  const v1 = [b.x - a.x, b.y - a.y, b.z - a.z], v2 = [d.x - c.x, d.y - c.y, d.z - c.z];
  const dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
  return dot / (Math.hypot(...v1) * Math.hypot(...v2) || 1);
};

export function fingerPattern(lm) {
  const palm = dist(lm[0], lm[9]);
  // A finger is extended when its segments are roughly in line and the tip is farther from the wrist than the PIP joint.
  const finger = (mcp, pip, dip, tip) => cos(lm[mcp], lm[pip], lm[dip], lm[tip]) > 0.6 && dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]) * 1.05;
  // The thumb is extended when it is straight and its tip sits well away from the palm centre.
  const thumb = cos(lm[2], lm[3], lm[3], lm[4]) > 0.75 && dist(lm[4], lm[9]) > palm * 0.6 && dist(lm[4], lm[5]) > palm * 0.35;
  return [thumb, finger(5, 6, 7, 8), finger(9, 10, 11, 12), finger(13, 14, 15, 16), finger(17, 18, 19, 20)].map((x) => (x ? 1 : 0)).join("");
}

export function classify(lm) {
  const f = fingerPattern(lm);
  const thumbUp = lm[4].y < lm[3].y && lm[3].y < lm[2].y && lm[4].y < lm[6].y;
  let key = null;
  if (f === "11111" || f === "01111") key = "HELLO";
  else if (f === "10000" && thumbUp) key = "THANKS";
  else if (f === "00000" || f === "10000") key = "YES";
  else if (f === "01100" || f === "11100") key = "MEDIUM";
  else if (f === "01110" || f === "11110") key = "OFFER";
  else if (f === "01000") key = "WHICH";
  else if (f === "00001" || f === "10001") key = "WATER";
  else if (f === "11000") key = "NO";
  return { pattern: f, key };
}
