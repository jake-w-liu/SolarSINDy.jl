# Base map of the station panel

`north-america_50m.json` holds the coastlines, country borders and state borders that the plotting library draws
below the stations. The library loads this file when it draws the map. By default it asks its public server, which
the rules of the page do not allow and which a computer without a connection to the internet cannot reach. The file
is therefore served from here, and `app.js` sets the library's `topojsonURL` to `/vendor/topojson/`.

| | |
|---|---|
| File | `north-america_50m.json` |
| Source | `topojson/dist/` of plotly.js 4.4.0 (MIT licence), also served as `https://cdn.plot.ly/un/north-america_50m.json` |
| Retrieved on | 27 December 2026 |
| Size | 583,684 bytes |
| SHA-256 | `0e1da50edca663ae29b0da44e0edd6d33fe48314b8c7bf92a18476604f97cf77` |
| Data | United Nations (coastlines, land, ocean, countries) and Natural Earth (lakes, rivers, states) |

The library forms the name from the `scope` and the `resolution` of the map in `renderNetwork`, here
`"north america"` and `50`. Another scope or resolution needs its own file in this folder. The tests of the
dashboard check that the server delivers this file and that it holds the layers of the map.
