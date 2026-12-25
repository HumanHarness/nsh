//! Which copy of the app holds what an app writes about itself for the current
//! user: its URL schemes, file types and folder verb (`linking.rs`) and its
//! notifications' icon and activator (`notifications.rs`). Each names one
//! executable, and one app may have several copies on a computer: the
//! installed one, and portable copies unpacked from the zip.
//!
//! The installed copy holds them. A portable copy takes them only when no
//! other copy that is still there does, so running one for a moment does not
//! leave the installed app's links opening it, or opening nothing once it is
//! deleted. A copy that has moved, or took the place of a deleted one, takes
//! them as it starts.

use std::path::Path;

use crate::login_item::{names, program, read_string, same_path};

/// Where installers list what they installed for the current user.
const UNINSTALL: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall";

/// Whether the copy running, `exe`, may write itself where `command`, a
/// registered command of the app `id`, is now.
pub(crate) fn takes(id: &str, command: Option<&str>, exe: &Path) -> bool {
    let Some(command) = command else {
        return true;
    };
    names(command, exe) || !program(command).exists() || installed(UNINSTALL, id, exe)
}

/// Whether `exe` is in the folder the app `id` was installed to by the
/// installer `nsh package` makes: Inno Setup lists an app under its id and
/// `_is1` (`nsh-cli`'s `windows.rs` writes the id).
fn installed(uninstall: &str, id: &str, exe: &Path) -> bool {
    let key = format!(r"{uninstall}\{id}_is1");
    let Ok(Some(folder)) = read_string(&key, "InstallLocation") else {
        return false;
    };
    let folder = folder.trim_end_matches(['\\', '/']);
    !folder.is_empty()
        && exe
            .parent()
            .is_some_and(|parent| same_path(Path::new(folder), parent))
}

#[cfg(test)]
mod tests {
    use windows::{
        Win32::System::Registry::{HKEY_CURRENT_USER, RegDeleteTreeW},
        core::HSTRING,
    };

    use super::*;

    const ID: &str = "com.example.nsh-copies-test";

    #[test]
    fn a_portable_copy_leaves_what_another_copy_there_holds() {
        let here = std::env::current_exe().unwrap();
        let held = format!("\"{}\" \"%1\"", here.display());
        let portable = Path::new(r"D:\Portable\App.exe");
        // The copy that holds it is there: it stays.
        assert!(!takes(ID, Some(&held), portable));
        // Its own, whatever the arguments after it.
        assert!(takes(ID, Some(&held), &here));
        // Nobody's, or that of a copy since deleted.
        assert!(takes(ID, None, portable));
        let gone = here.with_file_name("nsh-no-such-copy.exe");
        assert!(takes(
            ID,
            Some(&format!("\"{}\" -ToastActivated", gone.display())),
            portable
        ));
    }

    #[test]
    fn the_installed_copy_is_the_one_in_the_folder_the_installer_lists() {
        let root = format!(r"Software\nsh-test-copies-{}", std::process::id());
        let key = format!(r"{root}\{ID}_is1");
        let write = |folder: &str| {
            crate::login_item::write_string(&key, "InstallLocation", folder).unwrap();
        };
        let exe = Path::new(r"C:\Users\Ana\AppData\Local\Programs\App\App.exe");
        assert!(!installed(&root, ID, exe));
        write(r"c:\users\ana\AppData\Local\Programs\App\");
        assert!(installed(&root, ID, exe));
        assert!(!installed(&root, ID, Path::new(r"D:\Portable\App\App.exe")));
        assert!(!installed(&root, "com.example.other", exe));
        write("");
        assert!(!installed(&root, ID, Path::new("App.exe")));
        // SAFETY: a valid string; the test's own key.
        unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, &HSTRING::from(root)) }
            .ok()
            .unwrap();
    }
}
