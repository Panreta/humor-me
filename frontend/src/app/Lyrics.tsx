import type { LineSource, Lyrics as LyricsState } from "./useShow";
import styles from "./Lyrics.module.css";

// What a reader of the debug run sees for each source. Only "generated" was written for this show.
export const SOURCE_LABELS: Record<LineSource, string> = {
  generated: "written for this show",
  bridge: "filler line",
  bank: "hand-written bank line",
  cached: "line from an earlier show",
};

// Bits are 0-based on the wire, 1-based on screen. Filler sits between bits, so it names the one before it.
function bitChip({ bit, lastBit }: LyricsState): string | null {
  if (bit === undefined) return null; // an old server: the bit is unknown, so say nothing rather than guess
  if (bit !== null) return `Bit ${bit + 1}`;
  return lastBit === null ? "Before bit 1" : `After bit ${lastBit + 1}`;
}

// Debug mode only (D-138): the audience never reads the jokes. In debug the lines replace the wave; this is for the operator.
export default function Lyrics({ lyrics }: { lyrics: LyricsState }) {
  const placeholder = lyrics.source !== "generated";
  const chip = bitChip(lyrics);
  return (
    <div className={styles.lyrics} aria-live="polite">
      <p className={styles.chipRow}>{chip && <span className={styles.chip}>{chip}</span>}</p>
      <p className={styles.side} key={`prev-${lyrics.prev}`}>
        {lyrics.prev}
      </p>
      <p className={placeholder ? styles.placeholder : styles.current} key={`cur-${lyrics.current}`}>
        {lyrics.current}
      </p>
      <p className={styles.side} key={`next-${lyrics.next}`}>
        {lyrics.next}
      </p>
      <p className={styles.legend}>
        <span className={placeholder ? styles.tagPlaceholder : styles.tag}>{SOURCE_LABELS[lyrics.source]}</span>
        <span className={styles.key}>
          <span className={styles.dotGenerated} /> written for this show
          <span className={styles.dotPlaceholder} /> placeholder (filler, bank, earlier show)
        </span>
      </p>
    </div>
  );
}
