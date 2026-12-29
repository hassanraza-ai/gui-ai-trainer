# Forge extensions

Forge extensions add reusable project templates tabular file importers, and run report exporters to the workspace. Open **Browse extensions** to install a curated bundle or import a local JSON manifest. Installed entries are stored in this browser. Removing an extension does not remove projects created from its templates.

A manifest uses API version 1 and accepts up to eight templates. The maximum file size is 64 KB. Templates use the same project settings as Forge recipe links. An unsigned extension supplies structured model and training settings.

```json
{
  "apiVersion": 1,
  "id": "example.classroom",
  "version": "1.0.0",
  "name": "Classroom examples",
  "description": "A compact model for numerical CSV data.",
  "author": "Example Lab",
  "templates": [
    {
      "version": 1,
      "name": "Compact regression",
      "task": "tabular-regression",
      "labels": [],
      "model": {
        "name": "Compact MLP",
        "imageSize": 32,
        "layers": [
          { "id": "hidden", "type": "dense", "units": 24, "activation": "relu" }
        ]
      },
      "config": { "backend": "cpu", "epochs": 8 }
    }
  ]
}
```

Optional recipe settings include `config`, `augment`, and `graph`. Omitted settings use Forge defaults. Template names within a manifest must be unique. To install a new version of a local manifest, uninstall its previous version first.

## Publisher signatures

A Forge operator can configure a trusted P-256 public key with the build setting `VITE_FORGE_EXTENSION_JWK`. Generate or provision the private key outside this repository. Run `node scripts/sign-extension.mjs public-key key.pem` to obtain the public JSON value. A signed package wraps its manifest in a statement with `type: "forge-extension"` and a `manifest` field. Run `node scripts/sign-extension.mjs sign key.pem statement.json` and distribute the resulting JSON envelope.

For revocations, serve a second signed statement at a same-origin path configured with `VITE_FORGE_EXTENSION_REVOCATIONS`. Give it `type: "forge-revocations"`, an ISO timestamp in `expires`, and a `revoked` array of package IDs followed by `@` and the exact version. Forge refreshes that list before opening a signed template or running a signed importer. Keep the file reachable and renew it before expiration. The curated and unsigned local manifests remain available through the existing registry.

## Executable tabular importers

Install the curated **JSON rows importer** to convert a JSON array of scalar records. In a tabular project, open **Data**, select **Import with an extension**, and choose the file. Forge previews the returned rows and asks you to choose the target column before writing any data.

A publisher can include one `importer` in a signed manifest and use an empty `templates` array. Include `name`, `extensions` with the allowed lowercase file suffixes, `permission` set to `register:importer`, and a `module` string with up to 32 KiB of JavaScript. The module must synchronously export `importCsv(input)` and return CSV as a string.

Users grant the importer permission at installation. Forge gives the module the contents of the selected file and validates its output using the regular CSV importer. A Web Worker runs QuickJS with a 500 ms execution deadline, a 16 MiB VM heap, and a 256 KiB stack limit. Input and output each have a 1 MiB limit. The module has no network, DOM, or workspace API. A publisher revocation endpoint is required for external executable packages. [QuickJS runtime limits](https://github.com/justjake/quickjs-emscripten/blob/main/doc/quickjs-emscripten-core/classes/QuickJSRuntime.md)

## Executable run exporters

Install the curated **Training history exporter** to download per-epoch metrics as CSV. In **Ship**, choose a run, then select **Export with an extension**.

A signed manifest can include one `exporter` with a display `name`, an output `suffix` of `.csv`, `.json`, `.md`, or `.txt`, the permission `register:exporter`, and a `module` that synchronously exports `exportReport(input)`. The input is the run’s reproducibility JSON. It includes settings, labels, preprocessing, and metrics. The function returns the content of a local text download. The same sandbox limits and revocation rules apply.

## Project-local code nodes

In a tabular project, expand **Advanced custom table transform** under **Data → Tabular preprocessing**. Save an ES module that exports `transformFeatures(rows)`. Each row is an array of encoded numeric inputs. Return the same number of rows with the same feature width and finite values. The pipeline applies the transform when its Transform node is connected to the split stage.

A checkpoint snapshots the transform used in training. Forge applies that code before scoring, prediction, and permutation importance. Each batch executes in a bounded QuickJS runtime inside the training or prediction worker. Time and random-number APIs are disabled for these transforms.

Forge keeps the source in `.forja` backups and includes it in the ONNX and TensorFlow.js preprocessing metadata. Apply it before serving exported weights. Train projects with custom transforms in Forge and share runnable copies as project backups.

## Registered table nodes

A signed manifest can register a tabular node with a `node` object containing `name`, the permission `register:node`, and a `module` exporting `transformFeatures(rows)`. The input and output contract is the same as for project-local code. Install **Clip extreme table features** from the curated catalog to try a built-in node. Select it in **Data → Tabular preprocessing → Advanced custom table transform**.

Projects and checkpoints store the extension ID and exact release version. A restored project needs that same installed release to train or predict. Forge checks the publisher signature and revocation list before using an external node. An optional `forge` range such as `>=0.1 <0.2` sets an inclusive minimum and exclusive maximum for the compatible Forge version.

## Forge 2.0 compatibility

Extension API version 1 and project schema 1.0.0 are unchanged. The optional `forge` field refers to the application release. A publisher targeting the 2.0 series can use `">=2.0 <2.1"`. Test against each supported release before declaring a broader range. Reissue signed releases through the normal publishing process. Changing a signed manifest locally invalidates its signature.
