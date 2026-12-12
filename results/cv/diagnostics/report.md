# Detector diagnostics (133 human validation pages)

Pipeline filter: class-wise NMS 0.5, score >= 0.55. 95% intervals are page bootstraps; differences are paired against `small-refined`.

## Detection

| Detector | HW AP [95%] | ΔHW AP [95%] | Coverage [95%] | Missed | Extras [95%] | Tight@0.75 | formula/table/annotation AP | mAP |
| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: |
| small-refined | 0.5538 [0.529, 0.588] | — | 89.5% [85.8%, 92.7%] | 217 | 197 [144, 256] | 1399 | 0.501 / 0.607 / 0.310 | 0.5097 |
| large-human | 0.5450 [0.517, 0.578] | -0.0088 [-0.0212, +0.0051] | 83.7% [79.1%, 87.8%] | 339 | 151 [100, 213] | 1323 | 0.507 / 0.639 / 0.260 | 0.5182 |
| large-human_finish | 0.5505 [0.522, 0.586] | -0.0033 [-0.0187, +0.0119] | 84.7% [80.2%, 88.7%] | 318 | 161 [105, 228] | 1331 | 0.509 / 0.695 / 0.291 | 0.5312 |

## Missed eligible lines at score 0.55

| detector | source | wrong_class | merged | split | edge_iou_25_50 | weak_overlap | no_overlap | total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-human | all | 52 | 58 | 35 | 16 | 53 | 125 | 339 |
| large-human | archive | 2 | 9 | 0 | 3 | 7 | 9 | 30 |
| large-human | dictation | 0 | 30 | 20 | 6 | 15 | 27 | 98 |
| large-human | school | 35 | 12 | 12 | 2 | 13 | 76 | 150 |
| large-human | university | 15 | 7 | 3 | 5 | 18 | 13 | 61 |
| large-human_finish | all | 47 | 48 | 38 | 15 | 47 | 123 | 318 |
| large-human_finish | archive | 2 | 8 | 1 | 4 | 7 | 6 | 28 |
| large-human_finish | dictation | 0 | 22 | 22 | 5 | 20 | 23 | 92 |
| large-human_finish | school | 28 | 9 | 12 | 4 | 11 | 79 | 143 |
| large-human_finish | university | 17 | 9 | 3 | 2 | 9 | 15 | 55 |
| small-refined | all | 15 | 50 | 30 | 11 | 24 | 87 | 217 |
| small-refined | archive | 1 | 3 | 3 | 1 | 5 | 3 | 16 |
| small-refined | dictation | 0 | 28 | 10 | 6 | 6 | 14 | 64 |
| small-refined | school | 12 | 11 | 15 | 2 | 8 | 59 | 107 |
| small-refined | university | 2 | 8 | 2 | 2 | 5 | 11 | 30 |

## Unmatched handwritten predictions at score 0.55

| detector | source | merged | fragment | duplicate | edge_iou_25_50 | ineligible_handwriting | other_class_region | background | total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-human | all | 14 | 25 | 1 | 36 | 22 | 42 | 11 | 151 |
| large-human | archive | 5 | 0 | 0 | 2 | 3 | 0 | 0 | 10 |
| large-human | dictation | 5 | 2 | 1 | 17 | 2 | 0 | 1 | 28 |
| large-human | school | 3 | 22 | 0 | 9 | 15 | 26 | 10 | 85 |
| large-human | university | 1 | 1 | 0 | 8 | 2 | 16 | 0 | 28 |
| large-human_finish | all | 12 | 26 | 0 | 42 | 22 | 48 | 11 | 161 |
| large-human_finish | archive | 4 | 0 | 0 | 3 | 3 | 0 | 0 | 10 |
| large-human_finish | dictation | 2 | 3 | 0 | 23 | 2 | 0 | 1 | 31 |
| large-human_finish | school | 4 | 22 | 0 | 11 | 15 | 34 | 9 | 95 |
| large-human_finish | university | 2 | 1 | 0 | 5 | 2 | 14 | 1 | 25 |
| small-refined | all | 11 | 22 | 2 | 34 | 24 | 69 | 35 | 197 |
| small-refined | archive | 1 | 0 | 1 | 3 | 3 | 0 | 0 | 8 |
| small-refined | dictation | 3 | 2 | 1 | 11 | 2 | 1 | 7 | 27 |
| small-refined | school | 4 | 19 | 0 | 16 | 15 | 41 | 27 | 122 |
| small-refined | university | 3 | 1 | 0 | 4 | 4 | 27 | 1 | 40 |

## Threshold sweep (lines)

| threshold/ | missed/large-human | missed/large-human_finish | missed/small-refined | extras/large-human | extras/large-human_finish | extras/small-refined |
| --- | --- | --- | --- | --- | --- | --- |
| 0.4000 | 273 | 259 | 167 | 191 | 206 | 241 |
| 0.4500 | 282 | 271 | 181 | 173 | 187 | 226 |
| 0.5000 | 314 | 293 | 192 | 161 | 178 | 212 |
| 0.5500 | 339 | 318 | 217 | 151 | 161 | 197 |
| 0.6000 | 359 | 350 | 241 | 139 | 150 | 179 |

## Page CER

| TrOCR | Detector | Pad | Threshold | Page CER [95%] | Δ vs reference [95%] |
| --- | --- | ---: | ---: | --- | --- |
| A | small-refined | 0.00 | 0.40 | 0.1716 [0.1387, 0.2116] | — |
| A | small-refined | 0.00 | 0.45 | 0.1749 [0.1419, 0.2147] | — |
| A | small-refined | 0.00 | 0.50 | 0.1761 [0.1433, 0.2158] | — |
| A | small-refined | 0.00 | 0.55 | 0.1850 [0.1530, 0.2249] | — |
| A | small-refined | 0.00 | 0.60 | 0.1899 [0.1567, 0.2301] | +0.0048 [+0.0009, +0.0094] |
| A | small-refined | 0.05 | 0.55 | 0.1844 [0.1520, 0.2248] | -0.0007 [-0.0026, +0.0011] |
| A | small-refined | 0.10 | 0.55 | 0.1880 [0.1552, 0.2300] | +0.0029 [+0.0003, +0.0057] |
| A | large-human | 0.00 | 0.40 | 0.1868 [0.1518, 0.2288] | +0.0018 [-0.0111, +0.0151] |
| A | large-human | 0.00 | 0.45 | 0.1890 [0.1532, 0.2305] | +0.0040 [-0.0086, +0.0166] |
| A | large-human | 0.00 | 0.50 | 0.2009 [0.1654, 0.2420] | +0.0159 [+0.0021, +0.0296] |
| A | large-human | 0.00 | 0.55 | 0.2083 [0.1732, 0.2490] | +0.0232 [+0.0103, +0.0363] |
| A | large-human | 0.00 | 0.60 | 0.2135 [0.1793, 0.2526] | +0.0284 [+0.0152, +0.0412] |
| A | large-human_finish | 0.00 | 0.40 | 0.1865 [0.1514, 0.2288] | +0.0014 [-0.0094, +0.0135] |
| A | large-human_finish | 0.00 | 0.45 | 0.1880 [0.1532, 0.2300] | +0.0029 [-0.0073, +0.0134] |
| A | large-human_finish | 0.00 | 0.50 | 0.1965 [0.1617, 0.2386] | +0.0114 [+0.0012, +0.0218] |
| A | large-human_finish | 0.00 | 0.55 | 0.2017 [0.1674, 0.2428] | +0.0167 [+0.0060, +0.0273] |
| A | large-human_finish | 0.00 | 0.60 | 0.2103 [0.1769, 0.2494] | +0.0252 [+0.0146, +0.0370] |
| M | small-refined | 0.00 | 0.40 | 0.1629 [0.1303, 0.2032] | — |
| M | small-refined | 0.00 | 0.45 | 0.1664 [0.1343, 0.2065] | — |
| M | small-refined | 0.00 | 0.50 | 0.1676 [0.1352, 0.2071] | — |
| M | small-refined | 0.00 | 0.55 | 0.1764 [0.1443, 0.2172] | — |
| M | small-refined | 0.00 | 0.60 | 0.1816 [0.1491, 0.2226] | +0.0052 [+0.0014, +0.0096] |
| M | small-refined | 0.05 | 0.55 | 0.1757 [0.1438, 0.2157] | -0.0007 [-0.0032, +0.0016] |
| M | small-refined | 0.10 | 0.55 | 0.1787 [0.1462, 0.2200] | +0.0023 [+0.0001, +0.0049] |
| M | large-human | 0.00 | 0.40 | 0.1764 [0.1416, 0.2172] | -0.0000 [-0.0134, +0.0136] |
| M | large-human | 0.00 | 0.45 | 0.1786 [0.1437, 0.2205] | +0.0022 [-0.0115, +0.0158] |
| M | large-human | 0.00 | 0.50 | 0.1907 [0.1562, 0.2314] | +0.0143 [+0.0003, +0.0287] |
| M | large-human | 0.00 | 0.55 | 0.1982 [0.1636, 0.2390] | +0.0218 [+0.0081, +0.0361] |
| M | large-human | 0.00 | 0.60 | 0.2034 [0.1690, 0.2426] | +0.0269 [+0.0128, +0.0408] |
| M | large-human_finish | 0.00 | 0.40 | 0.1781 [0.1430, 0.2193] | +0.0017 [-0.0097, +0.0147] |
| M | large-human_finish | 0.00 | 0.45 | 0.1799 [0.1458, 0.2199] | +0.0034 [-0.0072, +0.0150] |
| M | large-human_finish | 0.00 | 0.50 | 0.1884 [0.1550, 0.2287] | +0.0120 [+0.0013, +0.0237] |
| M | large-human_finish | 0.00 | 0.55 | 0.1935 [0.1599, 0.2326] | +0.0171 [+0.0058, +0.0291] |
| M | large-human_finish | 0.00 | 0.60 | 0.2020 [0.1694, 0.2402] | +0.0256 [+0.0130, +0.0386] |
