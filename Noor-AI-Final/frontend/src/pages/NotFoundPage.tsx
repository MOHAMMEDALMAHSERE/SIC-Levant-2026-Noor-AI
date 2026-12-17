import { Link } from 'react-router'
import { PageContainer } from '../components/PageContainer'

export function NotFoundPage() {
  return <PageContainer title="الصفحة غير موجودة" description="قد يكون الرابط غير صحيح. يمكنك العودة إلى الرئيسية واختيار إحدى الميزات.">
    <Link to="/" className="button button--primary">العودة إلى الرئيسية</Link>
  </PageContainer>
}
