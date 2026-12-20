export function readFilters(search) {
  const params=new URLSearchParams(search);
  return Object.fromEntries(['search','genre','language','decade','rating','sort'].map(key=>[key,params.get(key)||'']));
}
export function filterAndSort(entries, filters) {
  const q=(filters.search||'').trim().toLocaleLowerCase();
  const result=entries.filter(f=>{
    if(q && !`${f.title} ${f.director||''}`.toLocaleLowerCase().includes(q)) return false;
    if(filters.genre && !f.genres.includes(filters.genre)) return false;
    if(filters.language && f.language!==filters.language) return false;
    if(filters.decade && (!f.year || Math.floor(Number(f.year)/10)*10!==Number(filters.decade))) return false;
    if(filters.rating==='unrated' && f.rating!=='') return false;
    if(filters.rating && filters.rating!=='unrated' && (f.rating===''||Number(f.rating)<Number(filters.rating))) return false;
    return true;
  });
  return result.sort((a,b)=>{
    if(filters.sort==='title') return a.title.localeCompare(b.title);
    if(filters.sort==='year') return (Number(a.year)||9999)-(Number(b.year)||9999)||a.title.localeCompare(b.title);
    if(filters.sort==='rating') return (b.rating===''?-1:Number(b.rating))-(a.rating===''?-1:Number(a.rating))||a.title.localeCompare(b.title);
    return (b.date||'').localeCompare(a.date||'')||a.title.localeCompare(b.title);
  });
}
