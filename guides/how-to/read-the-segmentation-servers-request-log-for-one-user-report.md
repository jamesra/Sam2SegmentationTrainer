(read-segmentation-request-log)=

# Read the segmentation server's request log for one user report

Find the lines in a segmentation server's log that belong to one annotator's outline request, read what each line
says, and tell a timeout from a model that found nothing and from a server fault.

When an annotator reports that an outline failed, came back wrong or took too long, the server's log shows what
the model was asked, where it got the tissue image from, how far the outline grew and how long that took. That
separates a model problem (an outline that does not follow the cell membrane, which matters for every
measurement made from it) from a network or Viking problem. The message Viking showed is explained in
[Segmentation server error messages](https://connectomes.pitt.edu/reference/segmentation-server-error-messages.html); this page is about the
server's side.

(read-segmentation-request-log-facts)=

## 1. Get the facts from the annotator

- **The time**, with their time zone. The server logs in UTC, so convert it.
- **The volume and section**, and the **location id** if the outline was for an existing annotation.
- **Which model**: the picker under **Annotation > Select Segmentation Service…**.
- **Their diagnostic log**, `%TEMP%\viking-seg-diag.log`, the lines around the time. Its times are the annotator's
  **local** time. It holds no passwords. The useful lines:

  % check: skip lines from Viking's diagnostic log, not a command
  ```text
  RequestSegmentation start gen=<n> fg=1 bg=0 bgShapes=0 fg0=(58202,58122) loc=- structure=- tilesReady=False
  SegmentAsync req=0 ds=1 visible=<n> promptTiles=1 vol=RC1 sec=181
  SegmentLocation location=<id> req=<n> cache=hit traced=no islands=1->1 rpc=212ms resample=3ms
  SegmentAsync req=0 DeadlineExceeded: <detail>
  ```

The server log names no person, except the tracer of a manual trace (step 4). You match a request by time,
volume, section and either the location id or the click position.

## 2. Read the log of the model that answered

Each model runs in its own container on the compute host, service `segmentation-<prefix>`
(`segmentation-server` for the default model). [Check which model answered an
outline](https://connectomes.pitt.edu/how-to/check-which-model-answered-an-outline.html) finds it when the annotator does not know.

On the compute host, save a window around the reported time first; a restart empties the log:

% check: skip runs on the compute host
```bash
docker logs --timestamps --since 2026-12-06T07:50:00Z --until 2026-12-06T08:00:00Z \
  $(docker ps -q --filter label=com.docker.compose.service=segmentation-v7) > seg-report.log 2>&1
```

From the dev box, the same window:

```powershell
stack.ps1 viking-segmentation logs -Service segmentation-v7 -Target compute -Since 2026-12-06T07:50:00Z -Until 2026-12-06T08:00:00Z -Tail 100000 > seg-report.log
```

Every line has the form `<date> <time>,<ms> <LEVEL> <logger>: <message>`, in UTC. One line repeats about every ten
minutes and is not a request: `Segmentation service <name> is local to <n> annotated volume(s): ...`.

## 3. Find the request

**An outline for an existing location** (auto-outline, a gallery, a job). The request id is the location id:

% check: skip runs on the compute host
```bash
grep -nE 'locations=\[?1471292\b|req=1471292\b' seg-report.log
```

**A click in Viking.** Viking sends these with `req=0`, so match the volume, the section and the click. The
server's `fg0=(x,y)` is Viking's `fg0` divided by the downsample (`ds=` on Viking's `SegmentAsync` line) and
rounded down:

% check: skip runs on the compute host
```bash
grep -nE 'vol=RC1\|sec=181\|.*fg0=\(5820[0-9],5812[0-9]\)' seg-report.log
```

That finds the request's last line (step 4). Its start is the `SegmentTiles req=...` line just before it with the
same `req=`, usually a few seconds earlier: the duration is on the last line.

No match in the window, and the time is right: the request never reached this container. Check the other models,
then the proxy.

(read-segmentation-request-log-lines)=

## 4. Read the request's lines

A location outline on RC1, section 181:

% check: skip lines from the server's log, not a command
```text
2026-12-06 11:34:37,672 INFO segmentation_server.server: SegmentLocation locations=1471292 section=181 tileset=TEM.Quantized readable=True provides_images=False cache=0
2026-12-06 11:34:37,783 INFO segmentation_server.server: SegmentTiles req=1471292 peer=<address> agent=<gRPC user-agent> space=mosaic context=2 ch=TEM.Quantized ds=1 mask_threshold=0.500 use_mask_input=False islands=1 background_shapes=1 encoding=edge-confidence-v6
2026-12-06 11:34:38,347 INFO segmentation_server.server: SegmentTiles read 1 of 1 claimed tiles from context 2; the client is not asked for them
2026-12-06 11:34:40,219 INFO segmentation_server.server: SegmentTiles ok req=1471292 key=vol=RC1|sec=181|ch=TEM.Quantized|xf=TEM.Quantized|space=mosaic|ds=1 tiles=0 islands=1 segments=[(1, 47, 106)] rounds=2 predicted=3 in 2.464s session=bc385b9f requested_tiles=[(59, 55), (59, 56), (60, 55), (60, 56)] background_shapes=9 fg0=(57392,61135) fgbox=(57392,61135)-(57392,61135) bg=[]
2026-12-06 11:36:05,459 INFO segmentation_server.server: SegmentTiles cached req=1471292 vol=RC1 sec=181 ds=1 locations=[1471292] key=1471292 segments=1 threshold=0.500 grown_at=0.500
```

Only the start and end lines carry `req=`. The lines between them have no id. When several requests run at once,
their lines interleave, so match a middle line by its volume, section and tile or cell.

| Line | What it says |
|---|---|
| `SegmentLocation locations=<ids> section=<z> tileset=<name> readable=<bool> provides_images=<bool> cache=<n>` | An outline for saved locations. `readable=True`: the server reads the section's tiles itself. `cache`: `0` use stored outlines, `1` refresh, `2` bypass. |
| `SegmentTiles req=<id> peer=<address> agent=<user-agent> space=<space> context=<id> ch=<channel> ds=<n> mask_threshold=<t> use_mask_input=<bool> islands=<n> background_shapes=<n> encoding=<name>` | Growth begins. `peer` and `agent` say who called and with which client build (a production Viking and a Viking Test show different agents); `space`, `context`, `ch` and `ds` are the coordinate space, annotation context, channel and downsample the request carried. `islands=0` is a prompt of clicks only. `encoding` is the model's prompt encoding ([Check which model answered an outline](https://connectomes.pitt.edu/how-to/check-which-model-answered-an-outline.html)). |
| `SegmentTiles start tile row=<r> col=<c> ds=<n> is not held; the walk asks for it` | The tile under the prompt is not cached yet. Normal. |
| `SegmentTiles <k> of <n> needed tiles were held by the server; ...` / `read <k> of <n> claimed tiles from context <id>; ...` | Where the tissue image came from: the server's cache, or the volume's own tiles read by the server. |
| `SegmentTiles tile row=<r> col=<c> is already being fetched for another stream; waiting up to 5.0s` | Another request is fetching the same tile; this one waits for it. |
| `UploadTile ok key=vol=...\|row=<r>\|col=<c> ... in <s>s` | Viking rendered and sent a tile the server could not read itself. |
| `SegmentTiles background for <n> cell(s): <m> shape(s)` | Neighbouring annotations sent as "not this cell", so the outline stops at them. |
| `tile_growth: SegmentTiles frontier at (<x>, <y>): the object meets uncovered area, continuing in cell row=<r> col=<c>` | The outline reached the edge of what was predicted and grows into the next cell. |
| `volume=<v> z=<section> x=<column> y=<row> Computing image embeddings ...`, `Embedding RAM hit ...` | The image encoder's work on one tile (upload lines) or one 512-pixel cell (prediction lines). |
| `tile_growth: SegmentTiles cell row=<r> col=<c> skipped: <reason>` (WARNING) | One window's masks did not fit the prompt; growth goes on without it. Not a failure. |
| `SegmentTiles ok req=<id> key=vol=<v>\|sec=<z>\|...\|space=<space>\|ds=<n> ... in <s>s ...` | **The answer.** See below. |
| `SegmentTiles cached req=<id> ... segments=<n> threshold=<t> grown_at=<t>` | Answered from the result store, without the model: an outline made earlier. Which model made it: [Check which model answered an outline](https://connectomes.pitt.edu/how-to/check-which-model-answered-an-outline.html), step 3. |
| `SegmentTiles traced req=<id> vol=<v> sec=<z> location=<id> tracer=<name>` | Answered with an outline a person traced in the gallery. The line names that person: don't paste it into tickets or chat. |

On the `ok` line:

- `segments=[(<island>, <width>, <height>)]`: one entry per piece of the outline, its size in model samples (4
  pixels each). An empty list means the model found nothing above the threshold.
- `rounds`: how many times growth asked for more tiles. `predicted`: model calls. `in <s>s`: the whole request,
  including waits for tiles.
- `requested_tiles=[(<row>, <column>), ...]`: every 1024-pixel tile the outline touched. A tile's row is `y // 1024`
  and its column `x // 1024`, in the request's grid (`space`, `ds`), Y up.
- `fg0`, `fgbox`, `bg`: the first click, the box around all clicks and the background clicks, in the same grid.

An `ok` line with a reasonable size means the server answered. If the annotator still saw a bad outline, the
question is the model, not the server: [Compare two segmentation models on the same
cells](compare-two-segmentation-models-on-the-same-cells.md).

(read-segmentation-request-log-outcomes)=

## 5. Tell a timeout from a model error and a fault

| Server lines for the request | Kind | What happened | Next |
|---|---|---|---|
| `SegmentTiles ok ...` | Answered | The model gave an outline. | The outline itself, as above. |
| `SegmentTiles req=<id> island <n>: <reason>` (WARNING), then `ERROR ... NO_MATCHING_MASK: <reason>` | Model found nothing | No mask fitted the prompt, for example `None of the <n> candidate mask(s) covers any of the <m> foreground point(s).` Viking shows `NO_MATCHING_MASK ...`. | Nothing on the server. Repeated on clear cells: the model ([Evaluate a model](evaluate-a-model-and-decide-whether-to-serve-it.md)). |
| `SegmentTiles req=<id> abandoned: no upload or TilesAnswer within 60s` (WARNING) | Timeout, waiting on Viking | The server asked Viking for tiles and got nothing for 60 seconds (`SEGMENTATION_TILE_ANSWER_TIMEOUT_SECONDS`). Viking shows `the segmentation request timed out; try again`. | Viking's side: a slow tile render, the annotator's network, or the proxy. |
| `SegmentTiles req=<id> abandoned: <k> of <n> mask tiles within 60s` (WARNING) | Timeout, waiting on Viking | A drawn mask arrived too slowly. | As above. |
| `SegmentTiles req=<id> abandoned: the client ended the stream while tiles or an answer were awaited` | Viking gave up | Viking closed the request, often its own 5-minute limit (`no tile request, tile or result for 5 minutes`). | Look at the `in` times of the requests just before: a slow server makes Viking give up. |
| `SegmentTiles req=<id> stopped after <s>s because the client cancelled the call` or `SegmentTiles req=<id> cancelled after <s>s` | Cancelled | Viking dropped the request, usually because the annotator clicked again (`RequestSegmentation supersede` in Viking's log). | Normal. |
| `Request refused: <what>=<n> is over the limit of <m>` (WARNING) | Over a limit | Too large a prompt, or too many requests at once. | [Segmentation server error messages](https://connectomes.pitt.edu/reference/segmentation-server-error-messages.html), Over a limit. |
| `SegmentLocation context=<id> refused: <reason>` | Refused | The server can't do this volume or location. | The same page, Server cannot answer for this volume. |
| `ERROR ... Tile segmentation failed` and a `Traceback` | Server fault | An error in the server; Viking shows status `Internal`. | Save the log window and send the traceback to the server's owner. |
| No line for the location at all, and Viking reports a failure | Refused before logging | A section the server can't read (`Section <z> of <volume> is not readable here ...`) is refused without a server line. Look for `VikingXML <url> could not be read (...)` just before. | [Segmentation server error messages](https://connectomes.pitt.edu/reference/segmentation-server-error-messages.html). |

A long `in <s>s` on an `ok` line with many `UploadTile` lines in it means the time went into Viking rendering
and sending tiles. A long time with few uploads and many `Computing image embeddings` lines means the GPU was busy,
often with other requests or a training run.

## Troubleshooting

| What you see | Cause | Fix |
|---|---|---|
| `ERROR ... Result cache trace lookup failed` with `sqlite3.OperationalError: duplicate column name: compressed`, right after a start | Several requests opened a volume's result store at once and each tried to update its layout. The request goes on and segments anew. | Nothing for the annotator. Fixed in Sam2Trainer 60e9f7b; gone once the next segmentation image is installed. |
| `Tile source failed row=<r> col=<c>: <error>` or `Tileset read for row=<r> col=<c> of <volume> failed (<error>)` | The server could not read a tile; it asks Viking for it. | Repeated: the tile path on the compute host ([Operate the segmentation server](operate-the-segmentation-server.md)). |
| Your `fg0` grep finds nothing, but `req=0` lines exist at that time | The click was in another space or downsample. | Match `space=` and `ds=` from Viking's `SegmentAsync` line; widen the digits in the pattern. |
| The window is empty | The container was recreated after the report. | `<root>/Logs/viking-segmentation/` holds the log saved before each restart ([Stack commands](https://connectomes.pitt.edu/reference/stack-commands.html)). |

## Related

  crosses, and what fails at each.
- [Operate the segmentation server](operate-the-segmentation-server.md): start-up and certificate lines.
