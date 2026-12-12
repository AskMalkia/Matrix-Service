pub struct Utils;

impl Utils {
    pub fn get_uri(is_debug: bool) -> &'static str {
        if is_debug {
            "http://localhost:3000"
        } else {
            "https://askmalkia.me"
        }
    }

    pub fn get_domain(is_debug: bool) -> &'static str {
        if is_debug {
            "localhost:3000"
        } else {
            "askmalkia.me"
        }
    }
}
