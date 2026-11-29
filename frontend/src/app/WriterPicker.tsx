"use client";

import { useEffect, useRef, useState } from "react";
import styles from "./page.module.css";

const API = "http://localhost:8000";

type Writer = { model: string; label: string; installed: boolean };
type Listing = { enabled: boolean; default: string | null; writers: Writer[] };

// Which local model writes tonight's jokes (D-127). Renders nothing when the backend has no local writer or cannot be
// reached: the show then starts with the server's own default.
export default function WriterPicker({ onChange }: { onChange: (writer: string | undefined) => void }) {
  const [data, setData] = useState<Listing | null>(null);
  const [value, setValue] = useState("");

  // The parent passes a new function on every render; calling it through a ref keeps the effects below from looping.
  const report = useRef(onChange);
  useEffect(() => {
    report.current = onChange;
  }, [onChange]);

  useEffect(() => {
    fetch(`${API}/writers`)
      .then((r) => r.json())
      .then((d: Listing) => {
        if (!d.enabled) return;
        const installed = d.writers.filter((w) => w.installed);
        const first = installed.find((w) => w.model === d.default) ?? installed[0];
        setData(d);
        setValue(first?.model ?? "");
        report.current(first?.model);
      })
      .catch(() => setData(null));
  }, []);

  if (!data) return null;
  const pick = (model: string) => {
    setValue(model);
    report.current(model);
  };
  return (
    <>
      <label className={styles.field}>
        <span>Writer</span>
        <select value={value} onChange={(e) => pick(e.target.value)}>
          {!value && <option value="" disabled />}
          {data.writers.map((w) => (
            <option key={w.model} value={w.model} disabled={!w.installed}>
              {w.label}
              {w.installed ? "" : " (not installed)"}
            </option>
          ))}
        </select>
      </label>
      {!value && <p className={styles.hint}>No writer installed: run ollama create humor-qwen3-B -f Modelfile.B in data/dpo/train/gguf</p>}
    </>
  );
}
