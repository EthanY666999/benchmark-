"""Resume the sealed Gemini controller after a truncated official GET."""

import http.client
from pathlib import Path
import sys
from urllib.parse import parse_qsl, urlencode

from gemini_batch import STAGE, BatchError, OfficialAPI, sha256
from gemini_v2_batch import checked_artifact
import gemini_v2_ordered_recovery as controller


PAGE_SIZE = 20


class OfficialReads(OfficialAPI):
    def call(self, endpoint, payload=None):
        if payload is not None:
            raise BatchError("The controller's read-only transport received a write")
        path, _, query = endpoint.partition("?")
        if path == "batches":
            parameters = dict(parse_qsl(query))
            parameters["pageSize"] = str(PAGE_SIZE)
            endpoint = f"{path}?{urlencode(parameters)}"
        try:
            return super().call(endpoint)
        except http.client.HTTPException as error:
            raise BatchError(f"Official Gemini request transport failure ({type(error).__name__})") from None


if __name__ == "__main__":
    if sys.argv[1:] != ["run"]:
        raise SystemExit(f"Usage: {sys.argv[0]} run")
    try:
        amendment, _ = checked_artifact(STAGE / "GEMINI_V2_ORDERED_READ_RECOVERY.json")
        if (amendment["runner_sha256"] != sha256(Path(__file__).read_bytes())
                or amendment["list_page_size"] != PAGE_SIZE
                or amendment["ordered_source_sha256"] != sha256(Path(controller.__file__).read_bytes())):
            raise BatchError("Official GET recovery does not match the sealed amendment")
        # Inject the read client while keeping the controller's frozen write, audit and budget code.
        controller.OfficialAPI = OfficialReads
        controller.main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
