"""Pure, explicitly installed URL policy for the observed official GCS route.

No imports authenticate, no files are changed, and no request is performed.
Install only into the verified, unchanged Source12 Public Publisher module.
The caller must bind this additional policy's source SHA in its private
execution and handoff evidence on both upload and publication nodes.
"""
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, parse_qsl
from contextlib import contextmanager
import hashlib, json, re

PUBLIC_PUBLISHER_SHA='cd2df7dc41ae185377dc6c8fc707d307f01fcfeb8ccbbc9febf8545f1bfea9d5'
OBSERVED_BUCKET_SHA='3e50b22cb533179a963024f48cea81643a38518a0560ad652144cdd9f0bebc3f'
POLICY='casmi26-source12-google-json-resumable-endpoint14-policy-v1'
ORIGINAL_URI_POLICY_SHA='c3c638f9be035a69fea49b43fe2a25d0ad0954d4f50d2f75e3bb478135176ad8'

class SessionPolicyRejected(ValueError):pass
def need(ok):
    if not ok:raise SessionPolicyRejected('invalid_signed_upload_session')

def validate_session_url(value):
    need(isinstance(value,str) and len(value)<=16384)
    p=urlsplit(value)
    try:port=p.port
    except ValueError:raise SessionPolicyRejected('invalid_signed_upload_session') from None
    need(p.scheme=='https' and port in (None,443) and p.username is None and p.password is None and not p.fragment)
    if p.hostname=='storage.googleapis.com':return value  # exact original host policy
    need(p.hostname=='www.googleapis.com')
    route=re.fullmatch(r'/upload/storage/v1/b/([a-z0-9._-]{3,222})/o',p.path)
    need(route is not None)
    need(hashlib.sha256(route[1].encode()).hexdigest()==OBSERVED_BUCKET_SHA)
    fields=parse_qsl(p.query,keep_blank_values=True,strict_parsing=True)
    need(len(fields)==2 and {k for k,v in fields}=={'uploadType','upload_id'})
    fields=dict(fields)
    need(fields['uploadType']=='resumable' and 1<=len(fields['upload_id'])<=8192
         and all(ord(c)>=33 and ord(c)!=127 for c in fields['upload_id']))
    return value

def source_binding():
    return {'format':POLICY,'policy_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'public_publisher_sha256':PUBLIC_PUBLISHER_SHA,'additional_exact_host':'www.googleapis.com',
            'additional_exact_route':'/upload/storage/v1/b/<pinned-bucket>/o',
            'observed_bucket_sha256':OBSERVED_BUCKET_SHA,'exact_query_key_names':['uploadType','upload_id'],
            'https_required':True,'credentials_forbidden':True,'fragments_forbidden':True,
            'redirect_policy_changed':False,'forwarded_auth_policy_changed':False,
            'server_md5_or_size_checks_changed':False,'original_uri_policy_sha256':ORIGINAL_URI_POLICY_SHA,
            'canonical_alias_transport_enabled':True,'original_session_url_record_retained':True,
            'canonical_alias_transport':{'from_host':'www.googleapis.com','to_host':'storage.googleapis.com',
                'scheme':'https','same_path_and_query':True,'original_response_and_journal_uri_retained':True}}

def canonical_endpoint(value):
    validate_session_url(value)
    p=urlsplit(value)
    if p.hostname!='www.googleapis.com':return value
    return urlunsplit(('https','storage.googleapis.com',p.path,p.query,''))

def install(public_publisher):
    path=Path(public_publisher.__file__)
    need(path.is_file() and not path.is_symlink()
         and hashlib.sha256(path.read_bytes()).hexdigest()==PUBLIC_PUBLISHER_SHA)
    binding=source_binding()
    existing=getattr(public_publisher,'_observed_google_resumable_policy_binding',None)
    if existing is not None:
        need(existing==binding);return binding
    original=public_publisher.gcs_session_url
    need(Path(original.__code__.co_filename)==path)
    def checked(value):
        try:
            if isinstance(value,str) and urlsplit(value).hostname=='storage.googleapis.com':return original(value)
            return validate_session_url(value)
        except (ValueError,TypeError,SessionPolicyRejected):
            raise public_publisher.PublishError('invalid_signed_upload_session') from None
    public_publisher.gcs_session_url=checked
    # Patch the existing class object, so submit backends that already inherit
    # this class acquire the same transport policy without source replacement.
    cls=public_publisher.OfficialBackend
    original_probe=cls._probe;original_upload_leaf=cls.upload_leaf
    def probe(self,url,size,md5):
        return original_probe(self,canonical_endpoint(url),size,md5)
    def upload_leaf(self,*args,**kwargs):
        api_complete=self.api.upload_complete
        original_secure=public_publisher.secure_sdk_upload_sessions
        def upload_complete(path,url,*more,**options):
            return api_complete(path,canonical_endpoint(url),*more,**options)
        @contextmanager
        def secure(expected_url):
            with original_secure(canonical_endpoint(expected_url)):yield
        self.api.upload_complete=upload_complete
        public_publisher.secure_sdk_upload_sessions=secure
        try:return original_upload_leaf(self,*args,**kwargs)
        finally:
            self.api.upload_complete=api_complete
            public_publisher.secure_sdk_upload_sessions=original_secure
    cls._probe=probe;cls.upload_leaf=upload_leaf
    public_publisher._observed_google_resumable_policy_binding=binding
    return binding

if __name__=='__main__':print(json.dumps(source_binding(),sort_keys=True))
