# JOSS paper

This directory holds the POUNCE paper for the Journal of Open Source
Software: `paper.md` and `paper.bib`.

## Where the paper lives

The paper lives on `main`, in this directory. It was drafted on the
`joss-paper` branch; that branch is superseded. At submission, point JOSS
at this repository and give `main` as the branch that holds
`paper/paper.md`.

## Building

```sh
make pdf     # JOSS's own build (openjournals/inara, via Docker) -> paper.pdf
make html    # quick preview with local pandoc -> paper.html
make words   # body word count; JOSS asks for 750-1750
make clean
```

`make pdf` needs Docker. The inara image is linux/amd64 only, so on Apple
Silicon it runs under emulation. The build outputs are ignored by git.
