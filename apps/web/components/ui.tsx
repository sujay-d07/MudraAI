import type { ButtonHTMLAttributes, ReactNode } from "react";

/** Round icon button. `label` is required: it is the accessible name and the tooltip. */
export function IconButton({ label, children, variant = "ghost", size = "md", className = "", ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { label: string; variant?: "ghost" | "solid" | "danger"; size?: "sm" | "md" | "lg" }) {
  const v = variant === "solid" ? "bg-solid text-solid-ink hover:opacity-85" : variant === "danger" ? "bg-bad text-white hover:opacity-85" : "text-muted hover:bg-hover hover:text-ink";
  const s = size === "sm" ? "size-8" : size === "lg" ? "size-10" : "size-9";
  return (
    <button type="button" aria-label={label} title={label} {...props} className={`grid shrink-0 cursor-pointer place-items-center rounded-full transition disabled:cursor-not-allowed disabled:opacity-35 ${v} ${s} ${className}`}>
      {children}
    </button>
  );
}

export function Button({ variant = "ghost", className = "", ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "ghost" | "outline" | "solid" }) {
  const v = variant === "solid" ? "bg-solid text-solid-ink hover:opacity-85" : variant === "outline" ? "border border-line hover:bg-hover" : "hover:bg-hover";
  return <button type="button" {...props} className={`inline-flex cursor-pointer items-center gap-2 rounded-full px-3.5 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${v} ${className}`} />;
}

/** Small rounded chip for suggestions and "did you mean" choices. */
export function Chip({ children, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { children: ReactNode }) {
  return (
    <button type="button" {...props} className="cursor-pointer rounded-full border border-line px-3 py-1.5 text-sm text-muted transition hover:bg-hover hover:text-ink">
      {children}
    </button>
  );
}

export function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={`relative h-6 w-10 shrink-0 cursor-pointer rounded-full transition ${checked ? "bg-solid" : "bg-surface"} border border-line`}
    >
      <span className={`absolute top-0.5 size-4.5 rounded-full transition-all ${checked ? "left-[18px] bg-solid-ink" : "left-0.5 bg-muted"}`} />
    </button>
  );
}

/** Segmented control (e.g. English | हिंदी). */
export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-full bg-surface p-1">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          onClick={() => onChange(o.value)}
          className={`cursor-pointer rounded-full px-4 py-1.5 text-sm font-medium transition ${value === o.value ? "bg-bg text-ink shadow-sm" : "text-muted hover:text-ink"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
