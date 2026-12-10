import requests
import random
import threading
import time
from contextlib import contextmanager

import O4_UI_Utils as UI

user_agent_generic="Mozilla/5.0 (X11; Linux x86_64; rv:52.0) Gecko/20100101 Firefox/52.0"
# In case of providers whose request do not follow a regular pattern, you can use code here to form it


############################################################################################################
# list of affected provider_codes
custom_url_list=('DK','DOP40','NIB','Here')
custom_url_list = custom_url_list+tuple([x + '_NAIP' for x in (
     'AL','AR','AZ','CA','CO','CT','DE','FL','GA','IA','ID','IL',
     'IN','KS','KY','LA','MA','MD','ME','MI','MN','MO','MS','MT',
     'NC','ND','NE','NH','NJ','NM','NV','NY','OH','OK','OR','PA',
     'RI','SC','SD','TN','TX','UT','VA','VT','WA','WI','WV','WY')])
############################################################################################################


############################################################################################################
# might get some session tokens here
############################################################################################################

# Denmark
DK_time=time.time()
DK_ticket=None
def get_DK_ticket():
    global DK_time, DK_ticket
    while DK_ticket=="loading":
        print("    Waiting for DK ticket to be updated.")
        time.sleep(3)
    if (not DK_ticket) or (time.time()-DK_time)>=3600:
        DK_ticket="loading"
        ssl_module = requests.packages.urllib3.util.ssl_
        previous_ciphers = getattr(ssl_module, "DEFAULT_CIPHERS", None)
        try:
            # urllib3 2.x no longer exposes DEFAULT_CIPHERS.  Keep the legacy
            # workaround only for versions that still provide the attribute.
            if previous_ciphers is not None:
                ssl_module.DEFAULT_CIPHERS = 'HIGH:!DH:!aNULL'
            DK_ticket=requests.get("https://sdfekort.dk/spatialmap?").content.decode().split('ticket=')[1].split("'")[0]
            DK_time=time.time()
        except Exception:
            # Do not leave other callers waiting forever after a failed fetch.
            DK_ticket=None
            raise
        finally:
            if previous_ciphers is not None:
                ssl_module.DEFAULT_CIPHERS = previous_ciphers
    return DK_ticket


_credential_request_timeout = 10
_credential_wait_timeout = 30


def _check_credential_cancelled(provider):
    if UI.is_cancel_requested():
        raise InterruptedError(UI.ui_text(
            f"{provider} credential request cancelled.",
            f"{provider} の認証情報取得がキャンセルされました。",
        ))


@contextmanager
def _credential_lock(lock, provider):
    deadline = time.monotonic() + _credential_wait_timeout
    while True:
        _check_credential_cancelled(provider)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(UI.ui_text(
                f"Timed out waiting for {provider} credentials.",
                f"{provider} の認証情報の待機がタイムアウトしました。",
            ))
        if lock.acquire(timeout=min(0.1, remaining)):
            break
    try:
        _check_credential_cancelled(provider)
        yield
        _check_credential_cancelled(provider)
    finally:
        lock.release()


# Germany DOP40
DOP40_time=time.time()
DOP40_cookie=None
_dop40_lock = threading.Lock()
def get_DOP40_cookie():
    global DOP40_time, DOP40_cookie
    with _credential_lock(_dop40_lock, "DOP40"):
        if not DOP40_cookie or time.time() - DOP40_time >= 3600:
            DOP40_cookie = None
            with requests.Session() as session:
                response = session.get(
                    'https://sg.geodatenzentrum.de/web_bkg_webmap/lib/bkgwebmap-0.12.4.all.min.js?bkg_appid=4cc455dc-a595-bbcf-0d00-c1d81caab5c3',
                    timeout=_credential_request_timeout,
                )
                response.raise_for_status()
                DOP40_cookie = response.headers['Set-Cookie'].split(';')[0]
            DOP40_time = time.time()
        return DOP40_cookie

# NorgeIbilder
NIB_time=time.time()
NIB_token=None
_nib_lock = threading.Lock()
def get_NIB_token():
    global NIB_time, NIB_token
    with _credential_lock(_nib_lock, "NIB"):
        if not NIB_token or time.time() - NIB_time >= 3600:
            NIB_token = None
            response = requests.get(
                'https://www.norgeibilder.no', timeout=_credential_request_timeout
            )
            response.raise_for_status()
            NIB_token = str(response.content).split('nibToken')[1].split("'")[1][:-1]
            NIB_time = time.time()
        return NIB_token
        
# Here
Here_time=time.time()
Here_value=None
_here_lock = threading.Lock()
def get_Here_value():
    global Here_time, Here_value
    with _credential_lock(_here_lock, "Here"):
        if not Here_value or time.time() - Here_time >= 10000:
            Here_value = None
            response = requests.get('https://wego.here.com', timeout=_credential_request_timeout)
            response.raise_for_status()
            js_path = str(response.content).split('<script defer="defer" src="')[1][:100].split('"')[0]
            _check_credential_cancelled("Here")
            response = requests.get('https://wego.here.com' + js_path, timeout=_credential_request_timeout)
            response.raise_for_status()
            Here_value = str(response.content).split('APP_KEY:"')[1][:100].split('"')[0]
            Here_time = time.time()
        return Here_value

############################################################################################################

def custom_wms_request(bbox,width,height,provider):
    if provider['code']=='DK':
        (xmin,ymax,xmax,ymin)=bbox
        bbox_string=str(xmin)+','+str(ymin)+','+str(xmax)+','+str(ymax)
        url="http://kortforsyningen.kms.dk/orto_foraar?TICKET="+get_DK_ticket()+"&SERVICE=WMS&VERSION=1.1.1&FORMAT=image/jpeg&REQUEST=GetMap&LAYERS=orto_foraar&STYLES=&SRS=EPSG:3857&WIDTH="+str(width)+"&HEIGHT="+str(height)+"&BBOX="+bbox_string
        return (url,None)
    elif provider['code']=='DOP40':
        (xmin,ymax,xmax,ymin)=bbox
        bbox_string=str(xmin)+','+str(ymin)+','+str(xmax)+','+str(ymax)
        url="http://sg.geodatenzentrum.de/wms_dop40?&SERVICE=WMS&VERSION=1.1.1&FORMAT=image/jpeg&REQUEST=GetMap&LAYERS=rgb&STYLES=&SRS=EPSG:25832&WIDTH="+str(width)+"&HEIGHT="+str(height)+"&BBOX="+bbox_string
        fake_headers={'User-Agent':user_agent_generic,'Accept':'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8','Connection':'keep-alive','Accept-Encoding':'gzip, deflate','Cookie':get_DOP40_cookie(),'Referer':'http://sg.geodatenzentrum.de/web_bkg_webmap/applications/dop/dop_viewer.html'}
        return (url,fake_headers)
    elif '_NAIP' in provider['code']:
        (xmin,ymax,xmax,ymin)=bbox
        url="https://gis.apfo.usda.gov/arcgis/rest/services/NAIP_Historical/"+provider['code']+"/ImageServer/exportImage?f=image&bbox="+str(xmin)+"%2C"+str(ymin)+"%2C"+str(xmax)+"%2C"+str(ymax)+"&imageSR=102100&bboxSR=102100&size="+str(width)+"%2C"+str(height)
        return (url,None)

def custom_tms_request(tilematrix,til_x,til_y,provider):
    if provider['code']=='NIB':
        NIB_token=get_NIB_token()
        url="https://tilecache.norgeibilder.no/arcgis/rest/services/Nibcache_UTM33_EUREF89_v2/MapServer/tile/"+str(tilematrix)+"/"+str(til_y)+"/"+str(til_x)+"?token="+NIB_token
        return (url,None)
    elif provider['code']=='Here':
        Here_value=get_Here_value()
        fake_headers={'User-Agent':user_agent_generic,'Accept':'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8','Connection':'keep-alive','Accept-Encoding':'gzip, deflate','Referer':'https://wego.here.com/'}
        url="https://maps.hereapi.com/v3/background/mc/"+str(tilematrix)+"/"+str(til_x)+"/"+str(til_y)+"/jpeg?apikey="+Here_value+"&style=satellite.day&ppi=100&size=256"
        return (url,fake_headers)
