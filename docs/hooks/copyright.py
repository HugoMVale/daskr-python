from datetime import date


def on_config(config, **kwargs):
    """Set the copyright notice of the site, with the current year."""
    config["copyright"] = f"Copyright &copy; 2026 - {date.today().year} Hugo Vale"
    return config
