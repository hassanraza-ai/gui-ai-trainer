# Forge extension manifests

Forge extensions add reusable project templates to the workspace. Open **Browse extensions** to install a curated bundle or import a local JSON manifest. Installed entries are stored in this browser. Removing an extension does not remove projects created from its templates.

A manifest uses API version 1 and accepts up to eight templates. The maximum file size is 64 KB. Templates use the same project settings as Forge recipe links. An extension supplies structured model and training settings and has no executable entry point.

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
