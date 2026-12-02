use std::{
    collections::BTreeSet,
    fs::{self, DirBuilder, File, OpenOptions},
    io,
    path::{Component, Path, PathBuf},
};

use serde_json::{Value, json};

use super::{
    inspect::{safe_io, select_checkpoint, summarize},
    v4::{V4Handle, V4Manifest, V4Store, store::sync_directory},
    verify::verify_objects,
};
use crate::{CalcFlowError, Result};

const DESTINATION: &str = "checkpoint export destination";

/// Export the latest managed v4 checkpoint to a new local root.
///
/// Call this blocking function on an offline, stable source root. The
/// destination must have an existing parent and sit outside the source.
/// The export streams and verifies reachable objects, then publishes the
/// manifest. The returned JSON summarizes the copied objects and their bytes.
///
/// # Errors
///
/// Returns an error for an existing or invalid destination, an invalid
/// checkpoint, or an unsuccessful copy or publication. A failed attempt can
/// leave a reserved destination. Use a fresh path when retrying such an attempt.
///
/// ```no_run
/// use calc_flow::export_checkpoint;
///
/// let report = export_checkpoint(".calc-flow-state/orders", "orders-backup")?;
/// println!("{report}");
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
pub fn export_checkpoint(root: impl AsRef<Path>, destination: impl AsRef<Path>) -> Result<Value> {
    let (namespace, manifest) = select_checkpoint(root.as_ref())?;
    let mut report = summarize(&manifest)?;
    let mut destination = ExportRoot::reserve(&namespace, destination.as_ref())?;
    let copied = verify_objects(
        &namespace,
        &manifest,
        Some(&mut |handle| destination.create_object(handle)),
    )?;
    destination.publish(&manifest)?;
    report["export"] = json!(copied);
    Ok(report)
}

struct ExportRoot {
    root: PathBuf,
    parent: PathBuf,
    created_directories: BTreeSet<PathBuf>,
}

impl ExportRoot {
    fn reserve(namespace: &Path, requested: &Path) -> Result<Self> {
        let source = namespace.parent().unwrap_or_else(|| Path::new("."));
        let source = fs::canonicalize(source).map_err(|error| safe_io("checkpoint root", error))?;
        let (parent, root) = destination_paths(requested)?;
        if parent.starts_with(source) {
            return Err(invalid_destination(
                "destination must be outside the checkpoint root",
            ));
        }
        create_root(&root)?;
        Ok(Self {
            created_directories: BTreeSet::from([root.clone()]),
            root,
            parent,
        })
    }

    fn create_object(&mut self, handle: &V4Handle) -> Result<File> {
        let relative = Path::new("manifests").join(&handle.relative_path);
        let (Some(directory), Some(filename)) = (relative.parent(), relative.file_name()) else {
            return Err(invalid_destination("invalid relative object path"));
        };
        let path = self.create_directory(directory)?.join(filename);
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(destination_io)
    }

    fn create_directory(&mut self, relative: &Path) -> Result<PathBuf> {
        let mut path = self.root.clone();
        for component in relative.components() {
            path.push(component);
            if self.created_directories.insert(path.clone()) {
                fs::create_dir(&path).map_err(destination_io)?;
            }
        }
        Ok(path)
    }

    fn publish(&mut self, manifest: &V4Manifest) -> Result<()> {
        self.create_directory(Path::new("manifests/lineage/manifests"))?;
        for directory in &self.created_directories {
            sync_directory(directory).map_err(redact_destination_error)?;
        }
        sync_directory(&self.parent).map_err(redact_destination_error)?;
        V4Store::new(self.root.join("manifests/lineage"))
            .publish_manifest(manifest)
            .map_err(redact_destination_error)?;
        Ok(())
    }
}

fn destination_paths(requested: &Path) -> Result<(PathBuf, PathBuf)> {
    let path: PathBuf = requested.components().collect();
    let basename = path
        .file_name()
        .filter(|name| {
            matches!(
                Path::new(name).components().next(),
                Some(Component::Normal(_))
            )
        })
        .ok_or_else(|| invalid_destination("destination must name a new directory"))?;
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = fs::canonicalize(parent).map_err(destination_io)?;
    let root = parent.join(basename);
    Ok((parent, root))
}

fn create_root(root: &Path) -> Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(root).map_err(|error| match error.kind() {
        io::ErrorKind::AlreadyExists => CalcFlowError::Conflict {
            resource: DESTINATION.into(),
            key: "existing path".into(),
        },
        _ => destination_io(error),
    })
}

fn invalid_destination(message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: DESTINATION.into(),
        message: message.into(),
    }
}

fn destination_io(error: io::Error) -> CalcFlowError {
    safe_io(DESTINATION, error)
}

fn redact_destination_error(error: CalcFlowError) -> CalcFlowError {
    match error {
        CalcFlowError::Io { source, .. } => destination_io(source),
        _ => CalcFlowError::Format {
            message: "checkpoint export manifest publication failed".into(),
        },
    }
}
