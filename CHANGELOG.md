# Changelog

All notable changes to Cortex are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). While the major version is 0, a minor version can contain breaking changes.

## [Unreleased]

### Changed

- Requires .NET 11 (was .NET 10), with the newest stable libraries; the package version is 0.5.0.

## [0.4.0] - 2026-12-27

### Changed

- NuGet package ID is now `Abderrelmsd.Cortex` (the `Abderrelmsd.` prefix avoids clashes on nuget.org). Namespaces and assembly names are unchanged. Packages come from nuget.org, so the GitHub Packages feed and its sign-in are gone from `nuget.config` and CI.

### Added

- Pictures: `CortexImage` (PNG, JPEG, WebP, GIF) as a part of a user message, and `CortexMessage.User(text, images)`, for all providers.
- GitHub Actions workflow that restores, builds, tests and packs on every push and pull request.
- `SECURITY.md` and this changelog.
- Package license (MIT) and tags in the NuGet package metadata.

### Removed

- Names of unreleased packages from the feed mapping in `nuget.config`.

## [0.3.1]

### Changed

- Package version raised to 0.3.1 so the `Abderrelmsd.` package can be published to nuget.org; the code is unchanged.

## [0.3.0]

The version current when this repository was made public. Earlier history was not kept in this file.
