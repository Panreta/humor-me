import type { LineSource, Lyrics as LyricsState } from "./useShow";
import styles from "./Lyrics.module.css";

// What a reader of the debug run sees for each source. Only "generated" was written for this show.
export const SOURCE_LABELS: Record<LineSource, string> = {
  generated: "written for this show",
  bridge: "filler line",
  bank: "hand-written bank line",
  cached: "line from an earlier show",
};

// Debug mode only (D-138): the audience never reads the jokes. The wave stays the show; this is for the operator.
export default function Lyrics({ lyrics }: { lyrics: LyricsState }) {
  const placeholder = lyrics.source !== "generated";
  return (
    <div className={styles.lyrics} aria-live="polite">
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
