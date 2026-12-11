use camino::Utf8PathBuf;

pub struct Utils;

impl Utils {
    #[cfg(debug_assertions)]
    pub fn path_from_workspace(target_path: &str) -> Utf8PathBuf {
        let workspace_path = env!("CARGO_WORKSPACE_DIR");

        let mut path = Utf8PathBuf::new();
        path.push(workspace_path);
        path.push(target_path);

        path
    }
}
