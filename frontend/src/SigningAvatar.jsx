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
          {torso && <path d={linePath(points, [1, 2, 8, 7, 1])} stroke="#cbd5e1" strokeWidth="2" fill="white" />}
          {[9, 5].map(width => <path key={width} d={linePath(points, [1, 3, 5]) + linePath(points, [2, 4, 6])} stroke={width === 9 ? '#475569' : 'white'} strokeWidth={width} fill="none" />)}
          {head && <ellipse cx={head[0]} cy={head[1] - 4} rx="16" ry="20" fill="white" stroke="#94a3b8" />}
          {animation.face_paths.map((indices, index) => <path key={index} d={linePath(points.slice(51), indices)} fill="none" stroke="#334155" strokeWidth="1.25" />)}
          {[[9, 5, '#059669'], [30, 6, '#4f46e5']].map(([offset, wrist, color]) => (
            <g key={offset} fill="none" stroke={color} strokeWidth="2">
              <path d={linePath([points[wrist], points[offset]], [0, 1])} />
              {fingers.map((indices, index) => <path key={index} d={linePath(points.slice(offset, offset + 21), indices)} />)}
            </g>
          ))}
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
          {[9, 5].map(width => <path key={width} d="m103 130-20 22 32 26m82-48 20 22-32 26" fill="none" stroke={width === 9 ? '#475569' : 'white'} strokeWidth={width} />)}
          {[115, 185].map(x => <g key={x} transform={`translate(${x} 178)`} fill="white" stroke="#4f46e5" strokeWidth="1.5"><circle r="6" /><path d="m-4-4-3-7m6 5-1-8m4 8 1-7m2 9 3-6" fill="none" /></g>)}
        </g>
      )}
    </svg>
  );
}
