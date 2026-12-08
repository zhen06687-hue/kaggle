# Read-only Dataset inventory pacing

The installed official Dataset client reads the complete directory tree, one
ListTree RPC per directory and page. A burst of those reads can produce HTTP429
even when a published Dataset is already READY.

The control-side Stage5 driver reuses the original
`src/utils/stage4_readonly_dataset_pacing.py` implementation
(`d8933f30191e30c6e9b65b33c6781728e793c83dfa6f2d7531fb1e8d13d06fdb`).
Its first real ListTree start waits70 seconds and subsequent starts are at
least1.5 seconds apart. One pacer spans the short-lived native client contexts
and the output-host verification rebind. An ExitStack restores all wrapped
instance methods on normal return or exception.

Only `list_tree_dataset_files` is paced. Its request objects, returned objects
and exceptions are unchanged; no call is cached, omitted, redirected or retried.
Native Save and competition Submit calls retain their original durable
once-only logic. Authentication, the prepared Notebook, Dataset version2 and
its file inventory are unchanged.

The additional local driver has SHA
`457ae8ce3790b41e8f0ce1dce7c00f0453f4f5a8701746f57fae17643c057013`.
Thirty-eight targeted fake-API/fake-clock tests passed; independent review also
checked normal and exceptional restoration. These local results do not assert
that a real Kaggle Notebook or competition submission has succeeded.
