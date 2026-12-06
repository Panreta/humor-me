import styles from "./RoomStrip.module.css";

// The room as the operator set it, in the setup form's own words. A strip rather than a sentence, so other
// show facts (such as which writer is speaking) can sit beside these as more items.
export default function RoomStrip({ items }: { items: [label: string, value: string][] }) {
  return (
    <dl className={styles.strip} aria-label="The room">
      {items.map(([label, value]) => (
        <div key={label} className={styles.item}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
