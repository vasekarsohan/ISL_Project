const fingers = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17]];

function linePath(points, indices) {
  let path = '';
  let connected = false;
  for (const index of indices) {
    if (points[index]) path += `${connected ? 'L' : 'M'}${points[index].join(' ')} `;
    connected = Boolean(points[index]);
  }
  return path;
}

function HandDetail({ hand, label, color, x }) {
  const wrist = hand[0];
  const palmBase = hand[9];
  const palmSize = wrist && palmBase && Math.hypot(palmBase[0] - wrist[0], palmBase[1] - wrist[1]);
  const visible = Number.isFinite(palmSize) && palmSize > 0.1;
  const center = visible && [(wrist[0] + palmBase[0]) / 2, (wrist[1] + palmBase[1]) / 2];
  const scale = visible && Math.min(4, 14 / palmSize);
  const detail = visible && hand.map(point => point && [
    28 + (point[0] - center[0]) * scale, 32 + (point[1] - center[1]) * scale,
  ]);
  return (
    <svg x={x} y="158" width="58" height="78" viewBox="0 0 58 78" overflow="hidden">
      <rect x="1" y="1" width="56" height="76" rx="6" fill="white" stroke="#d4dee5" />
      {visible && <svg x="2" y="2" width="54" height="58" viewBox="0 0 56 60" overflow="hidden">
        <path d={linePath(detail, [0, 5, 9, 13, 17, 0])} fill="#f4d5b8" stroke={color} />
        {fingers.map((indices, i) => <path key={i} d={linePath(detail, indices)} fill="none"
          stroke={color} strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />)}
      </svg>}
      <text x="29" y="70" textAnchor="middle" fontSize="7" fill="#334155">{label}</text>
    </svg>
  );
}

export function SigningAvatar({ animation, frame }) {
  const points = animation?.frames[frame]?.map(([x, y]) => x === null || y === null ? null : [150 + 63 * x, 111 + 63 * y]);
  const head = points?.[0];
  const torso = points?.[1] && points?.[2] && points?.[7] && points?.[8];
  return (
    <svg viewBox="0 0 300 245" className="w-full h-full" role="img" aria-label={points ? 'ISL signing avatar' : 'Signing avatar awaiting input'}>
      <circle cx="150" cy="122" r="88" fill="none" stroke="#e5e7eb" strokeDasharray="3 3" />
      <path d="M150 20v210" fill="none" stroke="#e5e7eb" strokeDasharray="2 4" />
      {points ? (
        <g strokeLinecap="round" strokeLinejoin="round">
          {torso && <path d={linePath(points, [1, 2, 8, 7, 1])} stroke="#203956" strokeWidth="2" fill="#344f70" />}
          {[10, 7].map(width => <path key={width} d={linePath(points, [1, 3, 5]) + linePath(points, [2, 4, 6])} stroke={width === 10 ? '#203956' : '#537498'} strokeWidth={width} fill="none" />)}
          {head && <ellipse cx={head[0]} cy={head[1] - 4} rx="18" ry="23" fill="#f3cfac" stroke="#94a3b8" />}
          {animation.face_paths.map((indices, index) => <path key={index} d={linePath(points.slice(51), indices)} fill="none" stroke="#334155" strokeWidth="1.25" />)}
          {[[9, 5, '#086c66'], [30, 6, '#794623']].map(([offset, wrist, color]) => (
            <g key={offset} fill="none" stroke={color} strokeWidth="1.65">
              <path d={linePath([points[wrist], points[offset]], [0, 1])} />
              <path d={linePath(points.slice(offset, offset + 21), [0, 5, 9, 13, 17, 0])}
                fill="#f4d5b8" strokeWidth="1.1" />
              {fingers.map((indices, index) => <path key={index} d={linePath(points.slice(offset, offset + 21), indices)} />)}
            </g>
          ))}
          <HandDetail hand={points.slice(30, 51)} label="Right hand" color="#794623" x={1} />
          <HandDetail hand={points.slice(9, 30)} label="Left hand" color="#086c66" x={241} />
        </g>
      ) : (
        <g strokeLinecap="round" strokeLinejoin="round">
          <path d="M96 225l7-97q47-14 94 0l7 97Z" fill="white" stroke="#cbd5e1" strokeWidth="1.5" />
          <path d="m134 121 16 23 16-23" fill="none" stroke="#94a3b8" strokeWidth="1.5" />
          <rect x="142" y="96" width="16" height="26" rx="6" fill="white" stroke="#cbd5e1" strokeWidth="1.5" />
          <ellipse cx="150" cy="72" rx="26" ry="31" fill="white" stroke="#64748b" strokeWidth="1.75" />
          <path d="M125 65q3-25 25-25t25 25q-10-12-25-12t-25 12Z" fill="#111827" />
          <path d="M136 65h9m10 0h9m-19 20h10" stroke="#475569" strokeWidth="1.5" />
          <circle cx="141" cy="70" r="2" fill="#111827" /><circle cx="159" cy="70" r="2" fill="#111827" />
          {[10, 7].map(width => <path key={width} d="m103 130-20 22 32 26m82-48 20 22-32 26" fill="none" stroke={width === 10 ? '#203956' : '#537498'} strokeWidth={width} />)}
          {[115, 185].map(x => <g key={x} transform={`translate(${x} 178)`} fill="white" stroke="#4f46e5" strokeWidth="1.5"><circle r="6" /><path d="m-4-4-3-7m6 5-1-8m4 8 1-7m2 9 3-6" fill="none" /></g>)}
        </g>
      )}
    </svg>
  );
}
