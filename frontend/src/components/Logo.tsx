/* CofoundrTN mark: two squares — two co-founders — interlock into the eight-point
   star found on Tunisian doors and zellige. The red core is the decision point
   (and the red of the Tunisian flag). */
export function LogoMark({ size = 36, onDark = true }: { size?: number; onDark?: boolean }) {
  const a = onDark ? "#FFFFFF" : "#123A73";
  const b = onDark ? "#7FB2F0" : "#2F6FC2";
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" role="img" aria-label="CofoundrTN logo">
      <g transform="translate(24 24)">
        <rect x="-13" y="-13" width="26" height="26" rx="2.5" fill="none" stroke={a} strokeWidth="3.6" />
        <rect x="-13" y="-13" width="26" height="26" rx="2.5" fill="none" stroke={b} strokeWidth="3.6" transform="rotate(45)" />
        <circle r="7.2" fill={onDark ? "#123A73" : "#FFFFFF"} />
        <circle r="4.2" fill="#E4002B" />
      </g>
    </svg>
  );
}

export function Logo() {
  return (
    <div className="row" style={{ gap: 10, flexWrap: "nowrap" }}>
      <LogoMark />
      <div>
        <div className="brand-word">
          Cofoundr<span className="brand-tn">TN</span>
        </div>
        <div className="brand-sub">Decision copilot for SaaS founders</div>
      </div>
    </div>
  );
}
