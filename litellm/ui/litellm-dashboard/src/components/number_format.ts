/** Compact display form for a count or token total, e.g. 1370 -> "1K". */
export const formatAbbreviatedNumber = (value: number, decimalPlaces: number = 0): string => {
  if (value >= 1000000) return (value / 1000000).toFixed(decimalPlaces) + "M";
  if (value >= 1000) return (value / 1000).toFixed(decimalPlaces) + "K";
  return value.toFixed(decimalPlaces);
};
